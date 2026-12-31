// Адаптация для Uvi использует только модель движений тела.
// Генератор и декодер работают в отдельных сессиях на CPU с точностью FP32.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { InferenceSession, Tensor } from 'onnxruntime-node';
import { createCondition, type Condition, type Segment } from './audio';
import { decode, state, type Steering } from './motion';
import { manifestSha256 } from './release.json';

export interface BodyStats {
  mean: number[];
  std: number[];
  mel_mean: number;
  mel_std: number;
  latent_std: number;
  rest: number[][];
  offsets: number[][];
  null_style: number;
}

interface Graph {
  sha256: string;
  inputs: Record<string, { type: 'INT64' | 'FLOAT'; shape: number[] }>;
  outputs: Record<string, { shape: number[] }>;
}

type Values = Record<string, ArrayLike<number>>;
const f = Math.fround;

function checked(dir: string, file: string, sha256: string): Buffer {
  const bytes = readFileSync(join(dir, file));
  if (createHash('sha256').update(bytes).digest('hex') !== sha256)
    throw Error('Invalid OpenANI file: ' + file);
  return bytes;
}

interface LoadedGraph {
  release(): Promise<void>;
  run(values: Values): Promise<Float32Array>;
}

async function graph(dir: string, name: string, spec: Graph): Promise<LoadedGraph> {
  const bytes = checked(dir, name + '.onnx', spec.sha256);
  const session = await InferenceSession.create(bytes, {
    executionProviders: ['cpu'],
    intraOpNumThreads: 2,
    interOpNumThreads: 1,
    graphOptimizationLevel: 'all',
    executionMode: 'sequential',
    // Между окнами потоки должны спать. Иначе активное ожидание ONNX Runtime
    // постоянно занимает почти два ядра, даже в тишине.
    extra: { session: { intra_op: { allow_spinning: '0' } } },
  });
  const [key] = Object.keys(spec.outputs);
  return {
    release: () => session.release(),
    async run(values: Values): Promise<Float32Array> {
      const feed: Record<string, Tensor> = {};
      for (const [k, { type, shape }] of Object.entries(spec.inputs)) {
        const a = values[k];
        feed[k] =
          type === 'INT64'
            ? new Tensor('int64', BigInt64Array.of(BigInt(a[0])), shape)
            : new Tensor('float32', a instanceof Float32Array ? a : Float32Array.from(a), shape);
      }
      const result = (await session.run(feed))[key];
      if (
        result.type !== 'float32' ||
        !(result.data instanceof Float32Array) ||
        result.dims.join() !== spec.outputs[key].shape.join() ||
        !result.data.every(Number.isFinite)
      )
        throw Error('Invalid OpenANI output');
      return result.data;
    },
  };
}

function guide(v: Float32Array, baseline: Float32Array): void {
  for (let j = 0; j < v.length; j++) v[j] = baseline[j] + f(1.5 * f(v[j] - baseline[j]));
}

// Одна последовательность на весь срок жизни исполнителя.
function noise(): Float32Array {
  const z = new Float32Array(192);
  for (let i = 0; i < z.length; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(1 - Math.random()));
    const angle = 2 * Math.PI * Math.random();
    z[i] = radius * Math.cos(angle);
    z[i + 1] = radius * Math.sin(angle);
  }
  return z;
}

export interface BodyModel {
  release(): Promise<void>;
  window(
    first: number,
    segments: Segment[],
    history: Float32Array[],
    steering: Steering,
    noise?: ArrayLike<number>,
    signal?: AbortSignal,
  ): Promise<{
    input: Condition;
    anchor: Float32Array;
    rest: Float32Array;
    poses: Float32Array[];
  }>;
}

export async function loadBody(dir: string): Promise<BodyModel> {
  const manifest: { graphs: Record<string, Graph>; data: Record<string, string> } = JSON.parse(
    checked(dir, 'manifest.json', manifestSha256).toString(),
  );
  const stats: BodyStats = JSON.parse(
    checked(dir, 'body.json', manifest.data['body.json']).toString(),
  );
  const mel = checked(dir, 'mel.f32', manifest.data['mel.f32']);
  const condition = createCondition(
    new Float32Array(mel.buffer, mel.byteOffset, mel.length / 4),
    stats,
  );
  const body = await graph(dir, 'body', manifest.graphs.body);
  const decoder = await graph(dir, 'decoder', manifest.graphs.decoder).catch(async (err) => {
    await body.release();
    throw err;
  });
  const rest = state(stats, [], {}, false).anchorPose;
  const blank = new Float32Array(80 * 72);
  const garment = new Float32Array(162);

  // Четыре шага Эйлера. В речи два последовательных усиления с округлением
  // после каждой операции, как в эталонном расчёте FP32.
  async function sample(
    input: Values,
    z: ArrayLike<number>,
    speaking: boolean,
    signal?: AbortSignal,
  ): Promise<Float32Array> {
    const flow = Float32Array.from(z);
    for (let i = 0; i < 4; i++) {
      // Текущий нативный вызов не прерываем. Не начинаем следующий
      // шаг устаревшего окна после Stop или прихода речи поверх покоя.
      signal?.throwIfAborted();
      const args = { ...input, x: flow, t: [i / 4] };
      const v = await body.run(args);
      if (speaking) {
        guide(v, await body.run({ ...args, mel: blank, gesture: [0], cue: [0, 0] }));
        guide(v, await body.run({ ...args, style: [stats.null_style] }));
      }
      for (let j = 0; j < flow.length; j++) flow[j] += v[j] / 4;
    }
    signal?.throwIfAborted();
    const latent = flow.map((v) => v * stats.latent_std);
    return decoder.run({ history: input.history, latent });
  }

  return {
    async release() {
      await Promise.all([body.release(), decoder.release()]);
    },
    async window(
      first: number,
      segments: Segment[],
      history: Float32Array[],
      steering: Steering,
      z: ArrayLike<number> = noise(),
      signal?: AbortSignal,
    ) {
      const input = condition(first, segments);
      const st = state(stats, history, steering, input.speaking);
      const decoded = await sample(
        {
          mel: input.mel,
          turn: input.turn,
          remaining: input.remaining,
          history: st.history,
          anchor: st.anchor,
          command: st.command,
          style: [18],
          gesture: [0],
          cue: [0, 0],
          garment,
        },
        z,
        input.speaking,
        signal,
      );
      const features = decoded.map((v, i) => f(f(v * stats.std[i % 370]) + stats.mean[i % 370]));
      const poses = decode(stats, features, st);
      if (poses.some((pose) => !pose.every(Number.isFinite))) throw Error('Invalid OpenANI pose');
      return { input, poses, anchor: st.anchorPose, rest };
    },
  };
}
