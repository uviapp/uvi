import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setImmediate as tick } from 'node:timers/promises';
import { VRMHumanoid, type VRM, type VRMHumanBones } from '@pixiv/three-vrm';
import {
  Bone,
  BufferGeometry,
  Float32BufferAttribute,
  Group,
  Mesh,
  Object3D,
  PerspectiveCamera,
  Quaternion,
  Skeleton,
  SkinnedMesh,
  Vector3,
} from 'three';
import type { BrowserWindow } from 'electron';
import {
  CompanionCursorControl,
  localCursor,
  supportsCursorTracking,
} from '../src/main/companion-cursor';
import { CompanionDrag } from '../src/main/companion-drag';
import { needsCompanionDock, startDockResize } from '../src/main/companion-dock';
import { regionPacket, type InputRegion } from '../src/main/x11-region';
import { WindowsCompanionPosition, windowsCompanionSize } from '../src/main/companion-position';
import { SeatController } from '../src/main/seat/controller';
import { attach, follow, inspectSeat, seatEdges, type WindowSurface } from '../src/main/seat/ledge';
import { windowSurfaces } from '../src/main/seat/windows';
import { interactionFact, reactionInstruction, shortReaction } from '../src/main/agent/interaction';
import type { AvatarCommand, AvatarInteraction } from '../src/preload/avatar-interaction';
import { IdleCatalog } from '../src/main/idle-animations/catalog';
import { hasAnimationPack } from '../src/main/mcp/animation-packs';
import { MouthStream } from '../src/main/speech/mouth';
import type { CompanionCursor } from '../src/preload/api/companion';
import type { IdleEntry } from '../src/preload/idle-animations';
import type { BodyBlock } from '../src/preload/openani';
import type { SpeechPosition } from '../src/preload/speech-audio';
import { AvatarViewport } from '../src/renderer/src/lib/avatar-viewport';
import { alphaSpans, framePixel, readArea } from '../src/renderer/src/lib/frame-alpha';
import { InteractionLayer } from '../src/renderer/src/lib/interaction/layer';
import { LimbAnchor, limbOf, usableLimb } from '../src/renderer/src/lib/interaction/target';
import { measureSupport } from '../src/renderer/src/lib/gestures/foot-support';
import { GestureLayer } from '../src/renderer/src/lib/gestures/layer';
import {
  type LegPose,
  readLegPose,
  STEP_LOOKAHEAD,
  STEP_PITCH,
} from '../src/renderer/src/lib/gestures/leg-motion';
import { LegPlayback } from '../src/renderer/src/lib/gestures/leg-playback';
import { bindPlayback } from '../src/renderer/src/lib/gestures/playback';
import { PoseFilter } from '../src/renderer/src/lib/gestures/poses';
import { type Humanoid, Rig } from '../src/renderer/src/lib/gestures/rig';
import { Stance } from '../src/renderer/src/lib/gestures/stance';
import { FullBodyFrame, WeightShift } from '../src/renderer/src/lib/gestures/weight-shift';
import { bindIdlePlayer } from '../src/renderer/src/lib/idle-player';
import { IdleScheduler } from '../src/renderer/src/lib/idle-scheduler';
import { LipPlayback } from '../src/renderer/src/lib/lipsync/playback';
import { MouthRig } from '../src/renderer/src/lib/lipsync/rig';

test('Avatar viewport leaves the last frame intact until the next draw', () => {
  const container = { clientWidth: 800, clientHeight: 600 };
  const writes: number[][] = [];
  const viewport = new AvatarViewport(container, {
    setDrawingBufferSize: (...size) => writes.push(size),
  });
  assert.equal(viewport.apply(1.25), 800 / 600);
  assert.deepEqual(writes, [[800, 600, 1.25]]);
  writes.length = 0;

  // Пока кадр пропущен по лимиту FPS, ширина успела вернуться к исходной.
  container.clientWidth = 801;
  viewport.invalidate();
  container.clientWidth = 800;
  viewport.invalidate();
  assert.equal(writes.length, 0);
  assert.equal(viewport.apply(1.25), undefined);
  assert.equal(writes.length, 0);

  // Ручной ресайз и смена дисплея попали в один кадр.
  container.clientWidth = 820;
  viewport.invalidate();
  container.clientWidth = 840;
  viewport.invalidate();
  assert.equal(writes.length, 0);
  assert.equal(viewport.apply(1.5), 840 / 600);
  assert.deepEqual(writes, [[840, 600, 1.5]]);
});

test('Avatar viewport skips hidden sizes and keeps camera framing on density changes', () => {
  const container = { clientWidth: 800, clientHeight: 600 };
  const writes: number[][] = [];
  const viewport = new AvatarViewport(container, {
    setDrawingBufferSize: (...size) => writes.push(size),
  });
  viewport.apply(1);
  container.clientHeight = 0;
  viewport.invalidate();
  assert.equal(viewport.apply(1), undefined);
  container.clientHeight = 500;
  viewport.invalidate();
  assert.equal(viewport.apply(1), 800 / 500);

  // Переход на Retina без изменения CSS-размера, затем снижение качества.
  assert.equal(viewport.apply(2), undefined);
  assert.equal(viewport.apply(2), undefined);
  assert.equal(viewport.apply(1), undefined);
  assert.deepEqual(writes, [
    [800, 600, 1],
    [800, 500, 1],
    [800, 500, 2],
    [800, 500, 1],
  ]);
});

test('Companion cursor maps content DIP to the actual WebGL buffer, including the edges', () => {
  const bounds = { x: -1200, y: -100, width: 800, height: 600 };
  const first = localCursor({ x: -1200, y: -100 }, bounds);
  const last = localCursor({ x: -401, y: 499 }, bounds);
  assert(first && last);
  assert.deepEqual(framePixel(first, 800, 600), { x: 0, y: 599 });
  assert.deepEqual(framePixel(last, 800, 600), { x: 799, y: 0 });
  assert.equal(localCursor({ x: -1201, y: 0 }, bounds), null);
  assert.equal(localCursor({ x: -400, y: 0 }, bounds), null);
  assert.equal(localCursor({ x: -500, y: 500 }, bounds), null);

  // Точка на четверти ширины и трети высоты. Смена плотности или адаптивного
  // качества меняет разрешение буфера независимо от положения окна на экране.
  const point = localCursor({ x: -1000, y: 100 }, bounds);
  assert(point);
  assert.deepEqual(framePixel(point, 1600, 1200), { x: 400, y: 799 });
  assert.deepEqual(framePixel(point, 1000, 750), { x: 250, y: 499 });
  assert.equal(framePixel(point, 0, 0), null);
  assert.equal(framePixel({ ...point, y: 600 }, 800, 600), null);
});

test('Companion alpha readback covers fast motion without moving the hit point', () => {
  const point = { x: 900, y: 700 };
  const still = readArea(point, point, 1960, 1500);
  assert.deepEqual(still, { x: 836, y: 636, width: 129, height: 129 });
  // На Retina за кадр курсор может пройти больше ширины исходного участка.
  const right = readArea(point, { x: 720, y: 700 }, 1960, 1500);
  assert.equal(right.height, still.height);
  assert(right.x <= point.x && right.x + right.width > point.x + 300);
  const left = readArea(point, { x: 1080, y: 700 }, 1960, 1500);
  assert(left.x <= point.x - 300 && left.x + left.width > point.x);
  const diagonal = readArea(point, { x: 300, y: 1200 }, 1960, 1500);
  assert(diagonal.width <= 1025 && diagonal.height <= 1025);
  assert(diagonal.x <= point.x && diagonal.x + diagonal.width > point.x + 600);
  assert(diagonal.y <= point.y - 600 && diagonal.y + diagonal.height > point.y);
  const corner = { x: 0, y: 79 };
  assert.deepEqual(readArea(corner, point, 100, 80), { x: 0, y: 0, width: 100, height: 80 });
});

test('Companion tracks the cursor except on native Wayland', () => {
  const wayland = { XDG_SESSION_TYPE: 'wayland' };
  assert(supportsCursorTracking('darwin', '', {}));
  assert(supportsCursorTracking('win32', '', {}));
  assert(supportsCursorTracking('linux', '', { XDG_SESSION_TYPE: 'x11' }));
  assert(supportsCursorTracking('linux', 'x11', wayland));
  assert(!supportsCursorTracking('linux', 'wayland', {}));
  assert(!supportsCursorTracking('linux', '', wayland));
  assert(!supportsCursorTracking('linux', '', { WAYLAND_DISPLAY: 'wayland-0' }));

  // Без глобальных координат остаётся ручное переключение всего окна.
  const changes: boolean[] = [];
  const win = {
    isDestroyed: () => false,
    setIgnoreMouseEvents: (ignore: boolean) => changes.push(ignore),
  };
  const control = new CompanionCursorControl(win as unknown as BrowserWindow, null, false, true);
  control.setReady(true);
  control.setClickThrough(true);
  control.setReady(false);
  control.setReady(true);
  control.setClickThrough(false);
  assert.deepEqual(changes, [true, false]);
});

test('X11 ShapeInput preserves transparent gaps and maps the bottom-up mask to DIP', () => {
  const rgba = new Uint8Array(4 * 3 * 2);
  [255, 16, 17, 0, 255, 255].forEach((a, i) => (rgba[4 * i + 3] = a));
  const spans = alphaSpans(rgba, 3, 2, 7, 5);
  assert.deepEqual([...spans], [2, 0, 7, 3, 0, 3, 2, 5, 5, 3, 7, 5]);
  const packet = regionPacket({ width: 7, height: 5, spans }, 0)!;
  assert.equal(packet.length, 32);
  assert.equal(packet.readUInt16LE(6), 3);
  assert.equal(packet.readUInt16LE(8), 2);
  assert.equal(packet.readUInt16LE(30), 5);
  assert.equal(regionPacket({ width: 7, height: 5, spans: spans.slice(1) }, 0), undefined);
});

function companionMouse(openRegion?: (fallback: () => void) => InputRegion): {
  control: CompanionCursorControl;
  changes: boolean[];
  points: (CompanionCursor | null)[];
  point: { x: number; y: number };
  hit: (id: number, value: boolean) => void;
  ipc: EventEmitter;
  contents: EventEmitter;
  win: EventEmitter;
} {
  const ipc = new EventEmitter();
  const senderFrame = {};
  const changes: boolean[] = [];
  const points: (CompanionCursor | null)[] = [];
  const contents = Object.assign(new EventEmitter(), {
    ipc,
    mainFrame: senderFrame,
    isDestroyed: () => false,
    send: (_channel: string, point: CompanionCursor | null) => points.push(point),
  });
  const win = Object.assign(new EventEmitter(), {
    webContents: contents,
    isDestroyed: () => false,
    getContentBounds: () => ({ x: 0, y: 0, width: 800, height: 600 }),
    setIgnoreMouseEvents: (ignore: boolean) => changes.push(ignore),
  });
  const point = { x: 200, y: 200 };
  const control = new CompanionCursorControl(
    win as unknown as BrowserWindow,
    () => point,
    false,
    false,
    openRegion,
  );
  function hit(id: number, value: boolean): void {
    ipc.emit('companion:cursorHit', { senderFrame }, id, value);
  }
  return { control, changes, points, point, hit, ipc, contents, win };
}

test('X11 ShapeInput accepts the first press without a cursor sample and honors click-through', (t) => {
  const updates: [boolean, number][] = [];
  let fail: () => void;
  const { control, changes, points, contents } = companionMouse((fallback) => {
    fail = fallback;
    return { update: (active, edge) => updates.push([active, edge]) };
  });
  t.after(() => control.setReady(false));
  const point = { x: 200, y: 200 };
  let released = 0;
  control.setReady(true);
  assert(control.capturePointer(point, () => released++));
  contents.emit('before-mouse-event', {}, { type: 'mouseUp', button: 'left' });
  assert.equal(released, 1);
  control.setResizable(true);
  assert(!control.capturePointer({ x: 1, y: 1 }, () => released++));
  control.setClickThrough(true);
  assert(!control.capturePointer(point, () => released++));
  control.setClickThrough(false);
  assert.deepEqual(updates, [
    [true, 0],
    [true, 5],
    [false, 5],
    [true, 5],
  ]);
  assert.deepEqual(changes, [true]);
  assert.equal(points.length, 0);
  fail!();
  assert.equal(points.at(-1)?.x, 200);
  assert.equal(changes.at(-1), true);
});

test('Companion mouse capture survives stale hits and yields to explicit click-through', (t) => {
  const { control, changes, points, point, hit, ipc, contents, win } = companionMouse();
  t.after(() => control.setReady(false));
  assert.deepEqual(changes, [true]);
  control.setReady(true);
  const first = points.at(-1)!.id;
  ipc.emit('companion:cursorHit', { senderFrame: {} }, first, true);
  hit(first, false);
  assert.deepEqual(changes, [true]);
  hit(first, true);
  hit(first, true);
  assert.deepEqual(changes, [true, false]);

  win.emit('will-move');
  win.emit('move');
  assert.equal(points.at(-1), null);
  hit(first, false);
  assert.deepEqual(changes, [true, false]);
  contents.emit('before-mouse-event', {}, { type: 'mouseUp', button: 'left' });
  const second = points.at(-1)!.id;
  assert.notEqual(first, second);
  hit(first, true);
  assert.equal(changes.at(-1), true);
  hit(second, true);
  assert.equal(changes.at(-1), false);

  win.emit('will-resize');
  control.setClickThrough(true);
  hit(second, true);
  assert.equal(changes.at(-1), true);
  point.x = 1;
  control.setResizable(true);
  control.setClickThrough(false);
  assert.equal(changes.at(-1), false);
  const edge = points.at(-1)!.id;
  control.setResizable(false);
  assert.equal(changes.at(-1), true);
  hit(edge, true);
  assert.equal(changes.at(-1), false);
  // Пока окно скрыто, поздний ответ не должен вернуть захват. После
  // возобновления даже для неподвижной мыши нужен новый замер.
  control.setReady(false);
  hit(edge, true);
  assert.equal(changes.at(-1), true);
  control.setReady(true);
  const restored = points.at(-1)!.id;
  assert.notEqual(restored, edge);
  hit(edge, true);
  assert.equal(changes.at(-1), true);
  hit(restored, true);
  assert.equal(changes.at(-1), false);
  win.emit('closed');
  hit(restored, true);
  assert.equal(changes.at(-1), true);
});

test('GNOME and KDE use the companion dock only on XWayland', () => {
  for (const env of [
    { XDG_CURRENT_DESKTOP: 'ubuntu:GNOME' },
    { XDG_SESSION_DESKTOP: 'gnome' },
    { XDG_CURRENT_DESKTOP: 'KDE' },
    { XDG_CURRENT_DESKTOP: 'Kubuntu:kde' },
    { XDG_SESSION_DESKTOP: 'plasma' },
  ]) {
    assert(needsCompanionDock(true, env));
    assert(!needsCompanionDock(false, env));
  }
  assert(!needsCompanionDock(true, { XDG_CURRENT_DESKTOP: 'LXQt', XDG_SESSION_DESKTOP: 'plasma' }));
  assert(!needsCompanionDock(true, { XDG_CURRENT_DESKTOP: 'X-KDE' }));
  assert(!needsCompanionDock(true, {}));
});

test('Dock resize preserves the opposite edge, aspect and limits even off screen', () => {
  const bounds = { x: -300, y: -50, width: 800, height: 600 };
  const resize = (x: number, y: number): ReturnType<typeof startDockResize> =>
    startDockResize(bounds, { x, y }, bounds, 0.5, 1.5);
  assert.equal(resize(5, 594), undefined);
  for (const x of [1, 400, 799]) {
    for (const y of [1, 300, 599]) {
      if (x === 400 && y === 300) continue;
      const move = resize(x, y)!;
      const dx = Math.sign(x - 400);
      const dy = Math.sign(y - 300);
      for (const delta of [-2, -0.25, 0, 0.25, 2]) {
        const rect = move({
          x: bounds.x + x + dx * bounds.width * delta,
          y: bounds.y + y + dy * bounds.height * delta,
        });
        const scale = Math.min(1.5, Math.max(0.5, 1 + delta));
        assert.equal(rect.width, bounds.width * scale);
        assert.equal(rect.height, bounds.height * scale);
        assert.equal(rect.x + (rect.width * (1 - dx)) / 2, bounds.x + 400 * (1 - dx));
        assert.equal(rect.y + (rect.height * (1 - dy)) / 2, bounds.y + 300 * (1 - dy));
      }
    }
  }
});

// ScreenWin::DIPToScreenRect округляет наружу весь прямоугольник вместе с началом.
function pixelLength(start: number, length: number, scale: number): number {
  return Math.ceil((start + length) * scale) - Math.floor(start * scale);
}

test('Windows companion keeps physical size at every pixel phase of a fractional display', () => {
  for (const scale of [1, 1.25, 1.5, 1.75, 2, 2.25]) {
    for (let n = 796; n < 804; n++) {
      const { width, height } = windowsCompanionSize({ width: n, height: n - 201 }, scale);
      assert(Math.abs(width - n) <= 2 && Math.abs(height - (n - 201)) <= 2);
      for (let start = -8; start <= 8; start++) {
        assert.equal(pixelLength(start, width, scale), pixelLength(0, width, scale));
        assert.equal(pixelLength(start, height, scale), pixelLength(0, height, scale));
      }
    }
  }
});

test('Windows carries reuse one size across repeated grabs, display changes, resize and reset', () => {
  const home = { width: 980, height: 750 };
  const point = { x: 0, y: 0 };
  let bounds = { x: 0, y: 0, ...home };
  let writes = 0;
  const position = new WindowsCompanionPosition(
    {
      isDestroyed: () => false,
      getPosition: () => [bounds.x, bounds.y],
      // Имитируем завышенное чтение размера после округления в Chromium.
      getContentBounds: () => ({ ...bounds, width: bounds.width + 1, height: bounds.height + 1 }),
      setBounds: (rect) => {
        assert(rect.x != null && rect.y != null && rect.width && rect.height);
        bounds = { x: rect.x, y: rect.y, width: rect.width, height: rect.height };
        writes++;
      },
    },
    home,
    ({ x }) => (x < 0 ? 1.5 : 1.25),
  );
  const drag = new CompanionDrag(
    position,
    { capturePointer: () => () => undefined },
    () => point,
    () => undefined,
    { available: () => false, react: () => assert.fail('Unexpected reaction') },
  );
  for (let id = 1; id <= 4; id++) {
    drag.input({ type: 'down', id, x: 50, y: 25, target: 'carry', silent: false });
    for (let x = -200; x < 200; x++) {
      point.x = x + 50;
      point.y = 25 - x;
      drag.input({ type: 'move', id });
      drag.moved();
      const scale = x < 0 ? 1.5 : 1.25;
      assert.deepEqual(bounds, { x, y: x === 0 ? 0 : -x, ...windowsCompanionSize(home, scale) });
    }
    drag.finish(true);
  }
  assert.equal(writes, 1600);
  position.rememberSize({ width: 800, height: 600 });
  position.setPosition(12, 31);
  assert.deepEqual(bounds, { x: 12, y: 31, width: 801, height: 601 });
  position.rememberSize(home);
  position.setPosition(15, 33);
  assert.deepEqual(bounds, { x: 15, y: 33, ...windowsCompanionSize(home, 1.25) });
});

test('Companion drag crosses both screen axes without passing negative zero to Electron', () => {
  const positions: number[][] = [];
  const point = { x: 234, y: 202 };
  const drag = new CompanionDrag(
    {
      getPosition: () => [0, 0],
      getContentBounds: () => ({ x: 0, y: 0, width: 800, height: 600 }),
      setPosition: (x, y) => positions.push([x, y]),
    },
    { capturePointer: () => () => undefined },
    () => point,
    () => undefined,
    { available: () => false, react: () => assert.fail('Unexpected reaction') },
  );
  drag.input({ type: 'down', id: 1, target: 'carry', silent: false, x: 234.5, y: 155.25 });
  const move = (): void => drag.input({ type: 'move', id: 1 });
  move();
  point.y = 155;
  move();
  point.x = NaN;
  move();
  point.x = 300;
  move();
  point.x = -300;
  point.y = -250;
  move();
  drag.finish();
  // Строгое сравнение различает 0 и -0.
  assert.deepEqual(positions, [
    [0, 47],
    [0, 0],
    [66, 0],
    [-534, -405],
  ]);
});

test('Only releasing a moved body can start a seat, even with interaction replies off', () => {
  const drops: number[] = [];
  const seat = {
    seated: false,
    detach: () => void (seat.seated = false),
    drop: (id: number) => void drops.push(id),
  };
  let position = [0, 0];
  const drag = new CompanionDrag(
    {
      getPosition: () => position,
      getContentBounds: () => ({ x: 0, y: 0, width: 800, height: 600 }),
      setPosition: (x, y) => {
        position = [x, y];
      },
    },
    { capturePointer: () => () => undefined },
    () => ({ x: position[0] + 35, y: 10 }),
    () => undefined,
    { available: () => false, react: () => assert.fail('Unexpected reaction') },
    seat,
  );
  const down = (id: number, target: AvatarInteraction, silent = false): void =>
    drag.input({ type: 'down', id, x: 10, y: 10, target, silent });
  const move = (id: number): void => drag.input({ type: 'move', id });
  const finish = (id: number, released = true): void =>
    drag.input({ type: 'finish', id, released });
  down(1, 'leftHand');
  finish(1);
  down(2, 'rightFoot');
  finish(2);
  down(3, 'carry', true);
  move(3);
  finish(3);
  down(4, 'carry');
  finish(4);
  down(5, 'carry');
  move(5);
  drag.input({ type: 'silence', id: 5 });
  finish(5);
  down(6, 'carry');
  move(6);
  drag.moved();
  finish(6, false);
  down(7, 'carry');
  move(7);
  finish(7);
  assert.deepEqual(drops, [7]);
  // С места его не сдвинули: после захвата он садится обратно.
  const grab = (id: number, target: AvatarInteraction, silent = false): void => {
    seat.seated = true;
    down(id, target, silent);
    assert.equal(seat.seated, false);
  };
  grab(8, 'leftHand');
  finish(8);
  grab(9, 'carry');
  finish(9);
  grab(10, 'rightHand');
  finish(10, false);
  grab(11, 'carry', true);
  finish(11);
  assert.deepEqual(drops, [7, 8, 9]);
});

test('Seat follows one exposed edge on a second display and never switches to a neighbour', () => {
  const areas = [{ x: -1280, y: -100, width: 1280, height: 800 }];
  const edge = { id: 8, x: -800, y: 240, width: 600, height: 350, normal: true };
  const cover = { ...edge, id: 9, normal: false, y: 230, height: 50 };
  const shape = { halfWidth: 40, above: 200, below: 180 };
  const point = { x: -420, y: 220 };
  assert.equal(attach([cover, edge], point, shape, areas, 40), null);
  const seat = attach([edge], point, shape, areas, 40);
  assert.deepEqual(seat, { id: edge.id, offset: 380 });
  assert.deepEqual(follow([{ ...edge, width: 200 }], seat, shape, areas), { x: -640, y: 240 });
  assert.deepEqual(follow([edge], seat, shape, areas), { x: -420, y: 240 });
  assert.equal(follow([{ ...edge, id: 10 }], seat, shape, areas), null);
  assert.equal(follow([cover, edge], seat, shape, areas), null);
  assert.equal(follow([{ ...edge, y: 80 }], seat, shape, areas), null);
});

test('Windows seat converts each surface to DIP on its own display without changing Z order', () => {
  const areas = [
    { x: -1600, y: 0, width: 1600, height: 900 },
    { x: 0, y: 0, width: 1920, height: 1080 },
  ];
  const windowsScreen = {
    screenToDipRect(win: BrowserWindow | null, rect: Electron.Rectangle): Electron.Rectangle {
      assert.equal(win, null);
      const scale = rect.x < 0 ? 1.5 : 1.25;
      return {
        x: rect.x / scale,
        y: rect.y / scale,
        width: rect.width / scale,
        height: rect.height / scale,
      };
    },
  };
  const window = { id: 4294967294, x: -1500, y: 600, width: 900, height: 450, normal: true };
  const other = { id: 10, x: 125, y: 375, width: 750, height: 500, normal: true };
  const panel = { id: 11, x: -1275, y: 585, width: 150, height: 90, normal: false };
  const shape = { halfWidth: 40, above: 150, below: 160 };
  const point = { x: -800, y: 400 };
  const windows = windowSurfaces([window, other], windowsScreen)!;
  assert.deepEqual(
    windows.map((w) => w.id),
    [window.id, other.id],
  );
  const seat = attach(windows, point, shape, areas, 30);
  assert.deepEqual(seat, { id: window.id, offset: 200 });
  const moved = windowSurfaces([{ ...other, id: window.id }], windowsScreen)!;
  assert.deepEqual(follow(moved, seat, shape, areas), { x: 300, y: 300 });
  const covered = windowSurfaces([panel, window], windowsScreen)!;
  assert.equal(attach(covered, point, shape, areas, 30), null);
  assert.equal(follow(covered, seat, shape, areas), null);
  assert.deepEqual(follow([...windows, covered[0]], seat, shape, areas), point);
  assert.equal(windowSurfaces([{ ...window, width: NaN }], windowsScreen), null);
});

test('Windows seat keeps the initial clearance check but follows until visible pixels touch the screen', () => {
  const display = { x: -1536, y: -64, width: 1536, height: 864 };
  const area = { ...display, height: 816 };
  const shape = { halfWidth: 60, above: 309, below: 318 };
  const edge = { id: 8, x: -1240, y: 346, width: 800, height: 400, normal: true };
  const point = { x: -920, y: edge.y };
  const seat = attach([edge], point, shape, [area], 40)!;
  for (const y of [100, 550]) {
    const moved = { ...edge, y };
    assert.equal(attach([moved], { ...point, y }, shape, [area], 40), null);
    assert.equal(follow([moved], seat, shape, [area]), null);
    assert.deepEqual(follow([moved], seat, shape, [display], true), { ...point, y });
    const cover = { ...moved, id: 9, normal: false };
    assert.equal(follow([cover, moved], seat, shape, [display], true), null);
    assert.equal(follow([cover], seat, shape, [display], true), null);
  }
  for (const y of [-65, 800]) {
    assert.equal(follow([{ ...edge, y }], seat, shape, [display], true), null);
  }
  const bounds = { x: -1200, y: -110, width: 800, height: 600 };
  assert.deepEqual(seatEdges(bounds, display), { top: 46, bottom: undefined });
  assert.deepEqual(seatEdges({ ...bounds, y: 255 }, display), { top: undefined, bottom: 545 });
  assert.deepEqual(seatEdges({ ...bounds, y: 0 }, display), { top: undefined, bottom: undefined });
});

test('Windows defers Snap overlap only during movement of the attached window and its release', () => {
  const areas = [{ x: 0, y: 0, width: 1536, height: 864 }];
  const shape = { halfWidth: 50, above: 220, below: 227 };
  const edge = { id: 8, x: 240, y: 330, width: 720, height: 390, normal: true };
  const point = { x: 560, y: 330 };
  const seat = attach([edge], point, shape, areas, 40)!;
  const snap = { ...areas[0], id: 17, normal: false };
  const moving = { ...edge, inMoveSize: true };
  const pixels = {
    screenToDipRect: (_win: BrowserWindow | null, rect: Electron.Rectangle) => rect,
  };
  const windows = windowSurfaces([snap, moving], pixels)!;
  assert.equal(attach(windows, point, shape, areas, 40), null);
  assert.deepEqual(inspectSeat(windows, seat, shape, areas, true), {
    point,
    moving: true,
  });
  assert.deepEqual(follow([snap, { ...moving, y: 145 }], seat, shape, areas, true), {
    x: 560,
    y: 145,
  });
  assert.equal(follow([{ ...snap, inMoveSize: true }, edge], seat, shape, areas, true), null);
  assert.deepEqual(inspectSeat([snap, edge], seat, shape, areas, true, true).point, point);
  assert.equal(follow([snap, edge], seat, shape, areas, true), null);
  assert.deepEqual(follow([edge], seat, shape, areas, true), point);
  assert.equal(inspectSeat([snap], seat, shape, areas, true, true).point, null);
  for (const change of [{ normal: false }, { y: -1 }, { width: 60 }]) {
    assert.equal(follow([snap, { ...moving, ...change }], seat, shape, areas, true), null);
  }
  assert.equal(windowSurfaces([{ ...moving, inMoveSize: 1 }], pixels), null);
});

test('X11 seat converts both corners with the desktop origin and keeps panel occlusion', () => {
  const pixels = {
    screenToDipPoint({ x, y }: Electron.Point) {
      return { x: (x - 1600) / 2, y: y / 2 };
    },
  };
  const panel = { id: 8, normal: false, x: 700, y: 680, width: 120, height: 40 };
  const edge = { id: 9, normal: true, x: 400, y: 700, width: 800, height: 600 };
  const windows = windowSurfaces([panel, edge], pixels)!;
  assert.deepEqual(windows[1], { id: 9, normal: true, x: -600, y: 350, width: 400, height: 300 });
  const areas = [{ x: -800, y: 0, width: 800, height: 700 }];
  const point = { x: -420, y: 351 };
  const shape = { halfWidth: 40, above: 180, below: 160 };
  assert.equal(attach(windows, point, shape, areas, 30), null);
  assert.deepEqual(attach(windows.slice(1), point, shape, areas, 30), { id: 9, offset: 180 });
});

test('A fullscreen Windows surface blocks the edge even when it cannot be a seat', () => {
  const area = { x: 0, y: 0, width: 1200, height: 800 };
  const full = { ...area, id: 1, normal: false };
  const edge = { id: 2, x: 100, y: 350, width: 700, height: 300, normal: true };
  const seat = { id: 2, offset: 250 };
  const shape = { halfWidth: 32, above: 150, below: 160 };
  const win = windowSurfaces([full, edge], { screenToDipRect: (_, rect) => rect })!;
  assert.equal(follow(win, seat, shape, [area]), null);
  const mac = windowSurfaces([full, edge])!;
  assert.deepEqual(follow(mac, seat, shape, [area]), { x: 350, y: 350 });
});

test('Seat ignores late responses and closes the helper on a new grab or lost full body', () => {
  const events: (number | null)[] = [];
  const reads: ((list: WindowSurface[]) => void)[] = [];
  const errors: ((error: string) => void)[] = [];
  const closed: number[] = [];
  const seat = new SeatController(
    {
      getContentBounds: () => ({ x: 100, y: 100, width: 784, height: 600 }),
      getPosition: () => [100, 100],
      setPosition: () => assert.fail('Unexpected movement'),
      isDestroyed: () => false,
    },
    () => [{ x: 0, y: 0, width: 1280, height: 800 }],
    (receive, fail) => {
      const count = reads.push(receive);
      errors.push(fail);
      return { request: () => undefined, close: () => closed.push(count) };
    },
    (id) => events.push(id),
  );
  const point = { x: 392, y: 270, halfWidth: 40, above: 200, below: 180 };
  const list = [{ id: 8, x: 200, y: 370, width: 640, height: 264, normal: true }];
  try {
    seat.setProbe({ ...point, x: NaN });
    seat.drop(1);
    assert.equal(reads.length, 0);
    seat.setProbe(point);
    seat.drop(2);
    seat.detach();
    seat.drop(3);
    reads[0](list);
    errors[0]('stale failure');
    assert.deepEqual(events, []);
    reads[1](list);
    assert.equal(seat.seated, true);
    seat.setProbe(null);
    reads[1](list);
    assert.equal(seat.seated, false);
    assert.deepEqual(events, [3, null]);
    seat.setProbe(point);
    seat.drop(4);
    reads[2]([]);
    assert.deepEqual(closed, [1, 2, 3]);
  } finally {
    seat.detach();
  }
});

test('Companion reacts once to confirmed movement, including a fast release before pull IPC', () => {
  const replies: AvatarInteraction[] = [];
  const sent: AvatarCommand[] = [];
  let available = true;
  let position = [0, 0];
  const mouseUp: Array<(point: { x: number; y: number }) => void> = [];
  const drag = new CompanionDrag(
    {
      getPosition: () => position,
      getContentBounds: () => ({ x: 0, y: 0, width: 800, height: 600 }),
      setPosition: (x, y) => {
        position = [x, y];
      },
    },
    {
      capturePointer: (_point, onMouseUp) => {
        mouseUp.push(onMouseUp);
        return () => undefined;
      },
    },
    () => ({ x: 70, y: 50 }),
    (command) => sent.push(command),
    { available: () => available, react: (target) => replies.push(target) },
  );
  const down = (id: number, target: string, silent = false): void =>
    drag.input({ type: 'down', id, x: 20, y: 50, target, silent });
  const pull = (id: number, x = 24): void => drag.input({ type: 'pull', id, x, y: 50 });
  down(1, 'unknown');
  pull(1);
  down(2, 'leftFoot');
  pull(1);
  pull(2, 23);
  pull(2, NaN);
  assert.deepEqual(replies, []);
  pull(2);
  pull(2, 80);
  mouseUp.at(-1)!({ x: 80, y: 50 });
  down(2, 'rightHand');
  pull(2);
  down(3, 'rightHand', true);
  pull(3);
  drag.finish();
  available = false;
  down(4, 'carry');
  available = true;
  drag.input({ type: 'move', id: 4 });
  drag.moved();
  assert.deepEqual(sent.at(-1), { type: 'move', id: 4, dx: 50 });
  assert.deepEqual(replies, ['leftFoot']);
  drag.finish();
  position = [0, 0];
  down(5, 'carry');
  drag.moved();
  assert.deepEqual(replies, ['leftFoot']);
  drag.silence();
  drag.input({ type: 'move', id: 5 });
  drag.moved();
  const stale = mouseUp.at(-1)!;
  drag.finish();
  position = [0, 0];
  down(6, 'carry');
  stale({ x: 90, y: 50 });
  drag.input({ type: 'finish', id: 5 });
  drag.input({ type: 'move', id: 6 });
  assert.deepEqual(replies, ['leftFoot']);
  drag.moved();
  assert.deepEqual(replies, ['leftFoot', 'carry']);
  position = [-500, 60];
  drag.moved();
  mouseUp.at(-1)!({ x: 20, y: 50 });
  assert.deepEqual(replies, ['leftFoot', 'carry']);
  down(7, 'rightHand');
  available = false;
  pull(7);
  available = true;
  pull(7);
  assert.deepEqual(replies, ['leftFoot', 'carry']);
  drag.finish();
  down(8, 'rightHand');
  mouseUp.at(-1)!({ x: 23, y: 50 });
  pull(8, 40);
  assert.deepEqual(replies, ['leftFoot', 'carry']);
  down(9, 'rightFoot');
  mouseUp.at(-1)!({ x: 24, y: 50 });
  pull(9, 40);
  assert.deepEqual(replies, ['leftFoot', 'carry', 'rightFoot']);
});

test('An interaction stores the anatomical side and keeps the response instruction transient', () => {
  assert.equal(interactionFact('rightHand'), 'The user is pulling your right hand.');
  assert.match(interactionFact('leftFoot'), /left foot/);
  assert.match(reactionInstruction('pt-BR'), /pt-BR/);
  assert.equal(reactionInstruction('en\nextra'), reactionInstruction('en'));
  assert.equal(shortReaction(' Держи крепче! Ещё фраза.'), 'Держи крепче!');
  assert.equal(shortReaction('どこに行くの？待って。'), 'どこに行くの？');
  assert.equal(shortReaction('  '), '');
});

test('Companion keeps pointer capture outside the frame until the same gesture ends', (t) => {
  const { control, changes, points, point, hit, contents, win } = companionMouse();
  t.after(() => control.setReady(false));
  let releases = 0;
  const capture = (): (() => void) | undefined =>
    control.capturePointer(point, () => {
      releases++;
    });
  control.setReady(true);
  assert.equal(capture(), undefined);
  point.x = 2;
  control.setResizable(true);
  assert.equal(changes.at(-1), false);
  assert.equal(capture(), undefined);
  point.x = 200;
  control.setResizable(false);
  const first = points.at(-1)!.id;
  hit(first, true);
  // Событие main может прийти до подтверждения захвата страницей.
  contents.emit('before-mouse-event', {}, { type: 'mouseDown', button: 'left' });
  const release = capture();
  assert(release);
  assert.equal(capture(), undefined);
  point.x = -20;
  contents.emit('before-mouse-event', {}, { type: 'mouseMove', movementX: -220 });
  win.emit('move');
  win.emit('resized');
  hit(first, false);
  assert.equal(points.at(-1), null);
  assert.equal(changes.at(-1), false);
  contents.emit('before-mouse-event', {}, { type: 'mouseUp', button: 'left' });
  assert.equal(releases, 1);
  assert.equal(changes.at(-1), true);

  point.x = 250;
  win.emit('move');
  hit(points.at(-1)!.id, true);
  const next = capture();
  assert(next);
  release();
  assert.equal(points.at(-1), null);
  control.setClickThrough(true);
  assert.equal(changes.at(-1), true);
  control.setClickThrough(false);
  hit(points.at(-1)!.id, true);
  const last = capture();
  assert(last);
  next();
  assert.equal(points.at(-1), null);
  last();
  assert(points.at(-1));
  contents.emit('before-mouse-event', {}, { type: 'mouseUp', button: 'left' });
  assert.equal(releases, 1);
  hit(points.at(-1)!.id, true);
  const paused = capture();
  assert(paused);
  control.setReady(false);
  paused();
  assert.equal(changes.at(-1), true);
});

test('Dev ignores stale animation packs and packaged Uvi needs no archives', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'uvi-packs-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const modules = join(dir, 'mcp-stdio', 'node_modules');
  const pack = join(modules, 'uvi-motions');
  const archives = join(dir, 'animation-packs');
  await mkdir(join(pack, 'animations'), { recursive: true });
  await mkdir(archives);
  await writeFile(join(pack, 'package.json'), '{"version":"1.0.7"}');
  await writeFile(join(pack, 'server.js'), '');
  await writeFile(join(pack, 'animations/manifest.json'), '{}');
  assert.equal(hasAnimationPack(dir, 'uvi-motions', true), false);
  await mkdir(join(modules, '@modelcontextprotocol/sdk'), { recursive: true });
  await writeFile(join(modules, '@modelcontextprotocol/sdk/package.json'), '{}');
  assert.equal(hasAnimationPack(dir, 'uvi-motions', true), true);
  assert.equal(hasAnimationPack(dir, 'uvi-motions', false), false);
  await writeFile(join(archives, 'uvi-motions-1.0.7.tgz'), '');
  assert.equal(hasAnimationPack(dir, 'uvi-motions', false), true);
  assert.equal(hasAnimationPack(dir, 'uvi-dances', false), false);
  await writeFile(join(pack, 'package.json'), '{"version":"1.0.6"}');
  assert.equal(hasAnimationPack(dir, 'uvi-motions', false), false);
});

test('The idle catalog accepts a user VRMA and skips a truncated file', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'uvi-idle-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const clip = await readFile('resources/animations/idle/Uvi-WeightShift.vrma');
  await writeFile(join(dir, 'Added.VRMA'), clip);
  await writeFile(join(dir, 'broken.vrma'), clip.subarray(0, -4));

  const catalog = new IdleCatalog(dir);
  const entries = await catalog.list();
  assert.equal(entries.length, 1);
  const [entry] = entries;
  assert.deepEqual(await catalog.read(entry.id, entry.version), clip);
});

test('Speech interrupts idle playback and a delayed file cannot start after cancellation', async (t) => {
  const entry: IdleEntry = {
    id: 'user',
    version: '1',
    weight: 1,
    cooldownSec: [0, 0],
    requiresLookAt: false,
  };
  const pending = Promise.withResolvers<Uint8Array>();
  const started: string[] = [];
  const stopped: string[] = [];
  let reads = 0;
  let now = 0;
  let fire: (() => void) | undefined;
  const scheduler = new IdleScheduler({
    list: async () => [entry],
    send: (_target, command) => player.command(command),
    now: () => now,
    random: () => 0,
    after(ms, callback) {
      fire = () => {
        now += ms;
        callback();
      };
      return () => {
        fire = undefined;
      };
    },
  });
  const player = bindIdlePlayer(
    {
      observeIdleAvailability: () => undefined,
      async playIdleAnimation(_bytes, { token }) {
        started.push(token);
        return true;
      },
      stopIdleAnimation(token) {
        if (token) stopped.push(token);
      },
    },
    {
      read: () => (++reads === 1 ? pending.promise : Promise.resolve(new Uint8Array(8))),
      confirm: async () => true,
    },
    (event) => {
      if (event.type !== 'availability') scheduler.event(event);
    },
  );
  t.after(() => player.dispose());

  // С началом речи idle-playback передаёт планировщику free=false.
  async function startIdle(): Promise<void> {
    scheduler.update('home', true, true);
    assert(fire);
    fire();
    await tick();
  }
  await startIdle();
  assert.equal(reads, 1);
  scheduler.update('home', false, true);
  pending.resolve(new Uint8Array(8));
  await tick();
  assert.deepEqual(started, []);

  await startIdle();
  assert.equal(started.length, 1);
  scheduler.update('home', false, true);
  assert.equal(stopped.at(-1), started[0]);
  assert.equal(fire, undefined);
});

function speechAt(frame: number, turnId = 1): SpeechPosition {
  return {
    type: 'position',
    turnId,
    playEpoch: 0,
    segment: 0,
    position: frame / 30,
    duration: frame < 8 ? 0.4 : 4,
    running: true,
    device: true,
  };
}

// На десятом отсчёте расходятся лодыжки и разгружается левая нога.
function stepPose(frame: number): LegPose {
  const change = frame >= 10;
  return {
    mid: new Vector3(0, 0.88, 0),
    span: new Vector3(change ? 0.26 : 0.18, change ? 0.02 : 0, 0),
    roll: 0,
    load: change ? 0.02 : 0,
    heel: change ? 0.07 : 0,
  };
}

test('Legs follow the same 30 Hz poses through chunk extensions at different render rates', () => {
  for (const fps of [8, 24, 30, 60, 120]) {
    const player = new LegPlayback(1);
    const frames: number[] = [];
    for (let i = 0; i <= 2 * fps; i++) {
      player.advance(
        speechAt((i * 30) / fps),
        1 / fps,
        (frame) => {
          frames.push(frame);
          return stepPose(frame);
        },
        'busy',
      );
      const [l, r] = player.state.feet;
      assert.equal(r.lengthSq(), 0);
      if (i === fps / 2) assert(l.y > 0 && l.x > 0);
      if (i === 2 * fps) {
        assert(Math.abs(l.x - 0.08 * 0.33 * 2.4 * 1.25) < 1e-8);
        assert.equal(l.y, 0);
      }
    }
    assert.deepEqual(
      frames,
      Array.from({ length: 61 + STEP_LOOKAHEAD }, (_, i) => i),
    );
  }
});

test('Inward steps share one clearance limit across turns and the return to neutral', () => {
  for (const outward of [false, true]) {
    const player = new LegPlayback(1, 0.03);
    const [left, right] = player.state.feet;
    const check = (): void => {
      assert(right.x - left.x <= 0.03 + 1e-8);
      assert(left.y === 0 || right.y === 0);
    };
    for (const side of [1, -1]) {
      const pose = (i: number): LegPose => {
        const p = stepPose(i - 8);
        p.span.x = 0.26;
        if (i >= 18) {
          p.span.set(outward && side === 1 ? 0.38 : 0.1, side * 0.02, 0.09);
          p.load *= side;
        }
        return p;
      };
      const planted = side === 1 ? right : left;
      const anchor = planted.clone();
      for (let f = 0; f < 76; f++) {
        player.advance(speechAt(f, side === 1 ? 1 : 2), 1 / 30, pose, 'busy');
        check();
        assert(planted.equals(anchor));
      }
    }
    // Вторая нога может шагнуть в глубину, даже исчерпав запас по ширине.
    assert(left.z > 0.05 && right.z < -0.05);
    assert(outward ? left.x > 0.05 : Math.abs(left.x + 0.03) < 1e-8);
    assert(Math.abs(right.x - (outward ? 0.03 : 0)) < 1e-8);
    for (let f = 0; f < 260; f++) {
      player.advance(null, 1 / 30, undefined, 'idle');
      check();
    }
    assert(left.lengthSq() === 0 && right.lengthSq() === 0);
  }
});

test('A step lands on the same beat when audio ends between render frames or Stop clears the clock', () => {
  function run(fps: number, stop: boolean): number[][] {
    const player = new LegPlayback(1);
    const samples: number[][] = [];
    for (let i = 0; i <= 2 * fps; i++) {
      const f = (i * 30) / fps;
      const time = { ...speechAt(f), duration: 0.5 };
      const cleared = stop && f >= 15;
      player.advance(
        cleared ? null : time,
        1 / fps,
        cleared ? undefined : stepPose,
        cleared ? 'listening' : 'busy',
      );
      if (Number.isInteger(f)) {
        const { feet, shift, pitch } = player.state;
        samples.push([...feet[0].toArray(), ...shift.toArray(), pitch]);
      }
    }
    return samples;
  }
  const expected = run(30, false);
  for (const fps of [60, 120]) {
    for (const stop of [false, true]) assert.deepEqual(run(fps, stop), expected);
  }
});

test('Y tilts the moving foot by up to eight degrees only in flight and absorbs the landing', () => {
  const player = new LegPlayback(1);
  const { state } = player;
  const foot = state.feet[0];
  const pose = (i: number): LegPose => stepPose(i - 30);
  const dt = 1 / 30;
  // Полный запас. Сигнал сети на кадре 40, перенос длится 25 отсчётов.
  for (let f = 0; f < 100; f++) {
    player.advance({ ...speechAt(f), duration: 4 }, dt, pose, 'busy');
    assert.equal(state.foot, 0);
    assert.equal(foot.y > 0, f >= 40 && f < 64);
    assert(state.pitch >= 0 && state.pitch <= STEP_PITCH);
    if (!foot.y) assert.equal(state.pitch, 0);
    if (f < 40) assert.equal(foot.lengthSq(), 0);
    if (f === 51) {
      assert(Math.abs(foot.y - 0.018) < 0.0002);
      assert(Math.abs((state.pitch * 180) / Math.PI - 8) < 0.01);
    }
    if (f === 67) assert.equal(state.absorb, 1);
    if (f >= 88) assert.equal(state.soften, 0);
  }
  assert(Math.abs(foot.x - 0.0792) < 1e-8);
  // Сигнал пятки сети сам по себе не должен давать перекат.
  const quiet = new LegPlayback(1);
  for (let f = 0; f < 100; f++) {
    quiet.advance(speechAt(f), dt, () => stepPose(20), 'busy');
    assert.equal(quiet.state.pitch, 0);
    assert.equal(quiet.state.feet[0].lengthSq(), 0);
  }
});

test('Late poses do not delay lift-off and an airborne foot lands even on Stop', () => {
  for (const stop of [false, true]) {
    const player = new LegPlayback(1);
    const dt = 1 / 30;
    let peak = 0;
    for (let f = 0; f < 65; f++) {
      const canceled = stop && f >= 16;
      player.advance(
        canceled ? null : { ...speechAt(f), duration: 16 / 30 },
        dt,
        canceled
          ? undefined
          : (i) => {
              assert(i < 16);
              return i <= f ? stepPose(i) : undefined;
            },
        canceled ? 'listening' : 'busy',
      );
      if (f < 10) assert.equal(player.state.pitch, 0);
      if (f === 10) assert(player.state.feet[0].y > 0);
      if (f === 15) assert(player.state.pitch > 0);
      peak = Math.max(peak, player.state.feet[0].y);
    }
    assert(peak > 0.01);
    assert.equal(player.state.pitch, 0);
    assert.equal(player.state.feet[0].y, 0);
  }
});

test('A preview stops at a missing pose and cannot cross a speech boundary', () => {
  const player = new LegPlayback(1);
  for (let f = 0; f < 9; f++) {
    player.advance(
      speechAt(f),
      1 / 30,
      (i) => {
        assert(i <= 9);
        return i < 9 ? stepPose(i) : undefined;
      },
      'busy',
    );
    assert.equal(player.state.pitch, 0);
  }
  for (let f = 0; f < 60; f++) {
    player.advance(speechAt(f, 2), 1 / 30, () => stepPose(20), 'busy');
    assert.equal(player.state.feet[0].lengthSq(), 0);
    assert.equal(player.state.pitch, 0);
  }
});

test('Stop finishes one step, holds the new stance through listening and thinking, then settles', () => {
  const player = new LegPlayback(1);
  const foot = player.state.feet[0];
  const dt = 1 / 30;
  for (let f = 0; f <= 15; f++) player.advance(speechAt(f), dt, stepPose, 'busy');
  assert(foot.y > 0);
  for (let f = 16; f < 40; f++) player.advance(null, dt, undefined, 'listening');
  assert.equal(foot.y, 0);
  assert(foot.x > 0.06);
  const planted = foot.clone();
  for (const mode of ['listening', 'busy'] as const) {
    for (let f = 0; f < 200; f++) {
      player.advance(null, dt, undefined, mode);
      assert(foot.equals(planted));
    }
  }
  assert.equal(player.state.shift.lengthSq(), 0);
  assert.equal(player.state.pitch, 0);
  for (let f = 0; f < 134; f++) player.advance(null, dt, undefined, 'idle');
  assert(foot.equals(planted));
  for (let f = 0; f < 40; f++) player.advance(null, dt, undefined, 'idle');
  assert.equal(foot.lengthSq(), 0);
});

test('A new question cancels a return to neutral while the toe is still planted', () => {
  for (const mode of ['listening', 'busy'] as const) {
    const player = new LegPlayback(1);
    const dt = 1 / 30;
    for (let f = 0; f < 60; f++) player.advance(speechAt(f), dt, stepPose, 'busy');
    const { state } = player;
    const planted = state.feet[0].clone();
    assert(planted.x > 0.06 && planted.y === 0);
    for (let f = 0; f < 133; f++) player.advance(null, dt, undefined, 'idle');
    assert.equal(state.pitch, 0);
    const preparation = state.soften;
    assert(preparation > 0);
    for (let f = 0; f < 150; f++) {
      player.advance(null, dt, undefined, mode);
      assert(state.feet[0].equals(planted));
      assert.equal(state.pitch, 0);
      if (f === 0) assert(state.soften > 0 && state.soften < preparation);
    }
    assert.equal(state.soften, 0);
    for (let f = 0; f < 100; f++) player.advance(null, dt, undefined, 'idle');
    assert.equal(state.pitch, 0);
    assert(state.feet[0].equals(planted));
  }
});

test('Missing poses, a new turn and voice attention never join unrelated stance changes', () => {
  for (const reason of ['gap', 'turn', 'voice', 'segment', 'epoch']) {
    const player = new LegPlayback(1);
    for (let f = 0; f < 40; f++) {
      const t = speechAt(f);
      if (f >= 10) {
        if (reason === 'turn') t.turnId++;
        if (reason === 'segment') t.segment++;
        if (reason === 'epoch') t.playEpoch++;
      }
      player.advance(
        t,
        1 / 30,
        f === 10 && reason === 'gap' ? undefined : stepPose,
        f >= 10 && reason === 'voice' ? 'listening' : 'busy',
      );
      assert(
        player.state.feet.every((v) => v.lengthSq() === 0),
        reason,
      );
    }
  }
});

// Две разные опоры на одном скелете без костей пальцев ног. Слева кончик
// привязан к голени, справа широкая подошва привязана к стопе.
function standingAvatar(withArms = false): {
  root: Object3D;
  human: Humanoid;
  geometry: BufferGeometry;
  hips: Bone;
  spine: Bone;
} {
  const root = new Object3D();
  const nodes = new Map<string, Bone>();
  function add(name: string, parent: Object3D, x: number, y: number): Bone {
    const bone = new Bone();
    bone.position.set(x, y, 0);
    parent.add(bone);
    nodes.set(name, bone);
    return bone;
  }
  const hips = add('hips', root, 0, 1);
  const spine = add('spine', hips, 0, 0.1);
  const head = add('head', spine, 0, 0.4);
  for (const side of ['left', 'right']) {
    const x = side === 'left' ? 0.1 : -0.1;
    const upper = add(side + 'UpperArm', spine, x, 0.25);
    if (withArms) {
      const lower = add(side + 'LowerArm', upper, x * 2.5, 0);
      const wrist = add(side + 'Hand', lower, x * 2.3, 0);
      add(side + 'IndexProximal', wrist, x * 0.6, 0);
      const little = add(side + 'LittleProximal', wrist, x * 0.65, 0);
      little.position.z = -0.025;
      const middle = add(side + 'LittleIntermediate', little, x * 0.3, 0);
      add(side + 'LittleDistal', middle, x * 0.18, 0);
      add(side + 'Eye', head, x * 0.3, 0.08);
    }
    const thigh = add(side + 'UpperLeg', hips, x, 0);
    const shin = add(side + 'LowerLeg', thigh, 0, -0.4);
    add(side + 'Foot', shin, 0, -0.4);
  }
  const geometry = new BufferGeometry();
  const points: number[] = [];
  const indices: number[] = [];
  const weights: number[] = [];
  for (let i = 0; i < 6; i++) {
    points.push(0.1, i * 0.001, 0, -0.1, 0.1, i * 0.04 - 0.05);
    indices.push(0, 0, 0, 0, 1, 0, 0, 0);
    weights.push(1, 0, 0, 0, 1, 0, 0, 0);
  }
  geometry.setAttribute('position', new Float32BufferAttribute(points, 3));
  geometry.setAttribute('skinIndex', new Float32BufferAttribute(indices, 4));
  geometry.setAttribute('skinWeight', new Float32BufferAttribute(weights, 4));
  const mesh = new SkinnedMesh(geometry);
  root.add(mesh);
  root.updateMatrixWorld(true);
  mesh.bind(new Skeleton([nodes.get('leftLowerLeg')!, nodes.get('rightFoot')!]));
  const human: Humanoid = {
    normalizedHumanBonesRoot: root,
    rawHumanBones: Object.fromEntries([...nodes].map(([key, node]) => [key, { node }])),
    getNormalizedBoneNode: (name) => nodes.get(name) ?? null,
  };
  return { root, human, geometry, hips, spine };
}

test('Carry follows the window in DIP at different frame rates and restores the live pose', () => {
  function run(fps: number): Quaternion[] {
    const { root, human, hips, spine } = standingAvatar();
    const camera = new PerspectiveCamera(45, 1, 0.01, 10);
    camera.position.set(0, 0.85, 2.8);
    const carry = new InteractionLayer(human, root);
    carry.updateFraming(camera, 600, 600, false);
    const foot = human.getNormalizedBoneNode('leftFoot')!;
    const origin = hips.position.clone();
    const base = spine.quaternion.setFromAxisAngle(new Vector3(1, 0, 0), 0.1).clone();
    const frames: Quaternion[] = [];
    for (const speed of [0, 600, -600, 0, 0]) {
      for (let i = 0; i < fps / 2; i++) {
        carry.restore();
        assert(hips.position.equals(origin) && spine.quaternion.equals(base));
        assert.equal(foot.quaternion.w, 1);
        if (!carry.active || speed) carry.move(speed / fps);
        carry.apply(1 / fps, camera);
      }
      assert(hips.position.y > origin.y && foot.quaternion.w < 1);
      frames.push(hips.quaternion.clone());
    }
    assert(frames[1].angleTo(frames[2]) > 0.2);
    assert(frames[0].angleTo(frames[4]) < 0.001);
    carry.release();
    carry.restore();
    spine.quaternion.identity();
    carry.apply(0.12, camera);
    const returning = hips.position.clone();
    const visible = hips.quaternion.clone();
    assert(returning.y > origin.y && returning.y < origin.y + 0.07);
    carry.move(0);
    carry.restore();
    carry.apply(0, camera);
    assert(hips.position.distanceTo(returning) < 1e-8);
    assert(hips.quaternion.angleTo(visible) < 1e-6);
    carry.release();
    carry.restore();
    carry.apply(0.4, camera);
    assert(!carry.active && hips.position.equals(origin));
    assert.equal(spine.quaternion.w, 1);
    return frames;
  }
  const reference = run(60);
  for (const fps of [24, 30, 120]) {
    run(fps).forEach((q, i) => assert(q.angleTo(reference[i]) < 1e-6));
  }
});

test('Carry requires the full avatar in frame even without window seating', () => {
  const { root, human, hips } = standingAvatar();
  const layer = new InteractionLayer(human, root);
  const camera = new PerspectiveCamera(45, 1, 0.01, 10);
  const origin = hips.position.clone();
  function drag(y: number, z: number): void {
    camera.position.set(0, y, z);
    layer.updateFraming(camera, 600, 600, false);
    layer.move(10);
    layer.restore();
    layer.apply(0.4, camera);
  }

  drag(1.35, 1.3); // По пояс
  assert(!layer.active && !layer.blocksSteps && hips.position.equals(origin));
  drag(0.4, 2.8); // Обрезана макушка
  assert(!layer.active);
  drag(1.15, 2.8); // Обувь у самого края
  assert(layer.active && hips.position.y > origin.y);
  drag(1.17, 2.8); // Край кадра срезал подошву во время переноса
  assert(!layer.active && !layer.blocksSteps && hips.position.equals(origin));
});

test('Seat accepts a fully visible shoe inside the step margin and rejects a cropped shoe', () => {
  const { root, human } = standingAvatar(true);
  const rig = new Rig(human);
  const { bounds } = measureSupport(rig, human, root, new Stance(rig).legs);
  const steps = new FullBodyFrame(rig, bounds);
  const layer = new InteractionLayer(human, root, () => undefined);
  const camera = new PerspectiveCamera(45, 1, 0.01, 10);
  const probe = (y: number): boolean => {
    camera.position.set(0, y, 2.8);
    camera.updateMatrixWorld();
    return !!layer.updateFraming(camera, 600, 600, false);
  };
  // Внизу остаётся около 2,5 пикселя из 600. Для начала шагов нужны 6.
  assert(probe(1.15));
  assert(!steps.visibleForSteps(camera));
  assert(probe(1.12));
  assert(steps.visibleForSteps(camera));
  assert(probe(1.15));
  assert(steps.visibleForSteps(camera));
  layer.sit();
  assert(layer.seated);
  assert(!probe(1.17));
  assert(!layer.seated && !steps.visibleForSteps(camera));
});

test('Seated wrists leave room for the fingers and turn both palms towards the lap', () => {
  const { root, human } = standingAvatar(true);
  // При высоких плечах и согнутых мизинцах одних замеров запястий
  // недостаточно. Кончики пальцев могут оказаться внутри бёдер.
  for (const side of ['left', 'right'] as const) {
    const sign = side === 'left' ? 1 : -1;
    human.getNormalizedBoneNode(`${side}UpperArm`)!.position.y += 0.07;
    const little = human.getNormalizedBoneNode(`${side}LittleProximal`)!;
    little.rotation.set(0, sign * 0.22, -sign * 0.36);
    human.getNormalizedBoneNode(`${side}LittleIntermediate`)!.rotation.z = -sign * 0.57;
    human.getNormalizedBoneNode(`${side}LittleDistal`)!.rotation.z = -sign * 0.285;
  }
  const camera = new PerspectiveCamera(45, 1, 0.01, 10);
  camera.position.set(0, 0.85, 2.8);
  camera.updateMatrixWorld();
  const layer = new InteractionLayer(human, root, () => undefined);
  assert(layer.updateFraming(camera, 600, 600, false));
  layer.sit();
  const rig = new Rig(human);
  const legs = new Stance(rig).legs;
  const wrists = [rig.get('leftHand')!, rig.get('rightHand')!];
  const fingers = [rig.get('leftLittleDistal')!, rig.get('rightLittleDistal')!];
  for (let frame = 0; frame < 90; frame++) {
    layer.restore();
    layer.apply(1 / 30, camera);
    if (frame < 15) continue;
    rig.readPose();
    for (const [i, wrist] of wrists.entries()) {
      const { thigh, shin, size } = legs[i];
      const mid = (thigh.position.y + shin.position.y) / 2;
      assert(wrist.position.y - mid > 0.14 * size);
      assert(new Vector3(0, -1, 0).applyQuaternion(wrist.world).y < -0.5);
      const finger = fingers[i];
      const tip = finger.offset.clone().applyQuaternion(finger.world).add(finger.position);
      assert(tip.y - mid > 0.07 * size);
    }
  }
});

test('Hand pull starts once at 4 DIP, preserves leg motion and releases to the live gesture', () => {
  const { root, human, hips } = standingAvatar(true);
  const camera = new PerspectiveCamera(45, 1, 0.01, 10);
  camera.position.set(0, 1, 2.8);
  camera.updateMatrixWorld();
  const layer = new InteractionLayer(human, root);
  const wrist = human.getNormalizedBoneNode('leftHand')!;
  const other = human.getNormalizedBoneNode('rightLowerArm')!;
  const leg = human.getNormalizedBoneNode('leftUpperLeg')!;
  const head = human.getNormalizedBoneNode('head')!;
  const eye = human.getNormalizedBoneNode('rightEye')!;
  const goal = wrist.localToWorld(new Vector3(0.03, 0.01, 0));
  const press = { x: 450, y: 210 };
  const anchor = new LimbAnchor('leftHand', wrist, camera, 600, 600, press, goal);
  assert(!layer.pull(anchor, { x: 453, y: 210 }));
  assert(!layer.active);
  assert(layer.pull(anchor, { x: 450, y: 206 }));
  assert(!layer.pull(anchor, { x: 430, y: 145 }));
  assert(!layer.blocksSteps);
  for (let i = 1; i <= 30; i++) {
    layer.restore();
    assert.equal(head.quaternion.w, 1);
    assert.equal(eye.quaternion.w, 1);
    hips.position.x = 0.001 * i;
    const step = leg.quaternion.setFromAxisAngle(new Vector3(1, 0, 0), i * 0.01).clone();
    layer.apply(1 / 60, camera);
    assert(leg.quaternion.equals(step) && hips.position.x === 0.001 * i);
  }
  assert(head.quaternion.y > 0 && eye.quaternion.y > 0);
  assert(eye.quaternion.angleTo(new Quaternion()) < (7.51 * Math.PI) / 180);
  assert(wrist.getWorldPosition(new Vector3()).y > goal.y);
  layer.release();
  layer.restore();
  const gesture = other.quaternion.setFromAxisAngle(new Vector3(0, 1, 0), 0.4).clone();
  layer.apply(0.3, camera);
  assert(!layer.active && other.quaternion.equals(gesture));
  assert.equal(eye.quaternion.w, 1);
});

test('Foot pull pins the opposite sole or tip and restores both legs after release', () => {
  for (const name of ['leftFoot', 'rightFoot'] as const) {
    const { root, human, hips } = standingAvatar(true);
    const camera = new PerspectiveCamera(45, 1, 0.01, 10);
    camera.position.set(0, 0.85, 2.4);
    camera.updateMatrixWorld();
    const layer = new InteractionLayer(human, root);
    const shoe = human.getNormalizedBoneNode('rightFoot')!;
    const tip = human.getNormalizedBoneNode('leftFoot')!;
    const point = (): Vector3 => tip.localToWorld(new Vector3(0, -0.2, 0));
    const initial = point();
    const planted = shoe.getWorldPosition(new Vector3());
    const joint = human.getNormalizedBoneNode(name)!;
    const press = { x: 300, y: 450 };
    const anchor = new LimbAnchor(
      name,
      joint,
      camera,
      600,
      600,
      press,
      joint.getWorldPosition(new Vector3()),
    );
    assert(!layer.pull(anchor, { x: 300, y: 447 }));
    assert(layer.pull(anchor, { x: 300, y: 446 }));
    assert(!layer.pull(anchor, { x: 300, y: 350 }));
    for (let i = 0; i < 50; i++) {
      layer.restore();
      assert.equal(hips.position.x, 0);
      assert(layer.blocksSteps);
      layer.apply(1 / 60, camera);
      assert.equal(tip.quaternion.w, 1);
      if (name === 'leftFoot') {
        assert(shoe.getWorldPosition(new Vector3()).distanceTo(planted) < 1e-6);
        assert(shoe.getWorldQuaternion(new Quaternion()).angleTo(new Quaternion()) < 1e-6);
      } else assert(point().distanceTo(initial) < 1e-6);
    }
    if (name === 'leftFoot') assert(point().y > initial.y + 0.1);
    else assert(shoe.getWorldQuaternion(new Quaternion()).angleTo(new Quaternion()) > STEP_PITCH);
    layer.release();
    for (let i = 0; i < 35; i++) {
      layer.restore();
      layer.apply(1 / 60, camera);
    }
    assert(!layer.active && !layer.blocksSteps);
    assert(point().distanceTo(initial) < 1e-6);
    assert(shoe.getWorldPosition(new Vector3()).distanceTo(planted) < 1e-6);
  }
});

test('A tip on a parallel bone belongs to the ankle and requires a support leg', () => {
  const { human } = standingAvatar();
  const foot = human.rawHumanBones.leftFoot!.node;
  const other = human.rawHumanBones.rightFoot!.node;
  const tip = new Bone();
  const child = new Bone();
  foot.parent!.add(tip);
  tip.add(child);
  tip.position.copy(foot.position);
  assert.equal(limbOf(child, human), 'leftFoot');
  tip.position.y += 0.1;
  assert.equal(limbOf(child, human), undefined);
  assert(usableLimb(human, 'leftFoot'));
  other.position.setScalar(0);
  assert(!usableLimb(human, 'leftFoot'));
  assert(!usableLimb(human, 'rightFoot'));
  assert(!usableLimb(human, 'rightHand'));
});

test('Dragging preserves the contact point and the camera of the frame where it began', () => {
  const joint = new Bone();
  joint.rotation.y = Math.PI;
  joint.position.set(0.5, 0.3, 0.1);
  const camera = new PerspectiveCamera(35, 980 / 750, 0.01, 50);
  camera.position.set(1, 0.8, 3);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  const press = { x: 640, y: 380 };
  const world = joint.localToWorld(new Vector3(0.03, -0.05, 0.01));
  const anchor = new LimbAnchor('rightHand', joint, camera, 980, 750, press, world);
  const shown = camera.clone();
  camera.position.z += 2;
  camera.updateMatrixWorld();
  assert(joint.localToWorld(anchor.local.clone()).distanceTo(world) < 1e-8);
  joint.position.x -= 1;
  assert(anchor.goal(press, new Vector3()).distanceTo(world) < 1e-8);
  const moved = anchor.goal({ x: -40, y: 405 }, new Vector3()).project(shown);
  const delta = moved.sub(world.project(shown));
  assert(Math.abs(delta.x * 490 + 680) < 1e-8);
  assert(Math.abs(delta.y * 375 + 25) < 1e-8);
  assert(Math.abs(delta.z) < 1e-8);
});

test('Y clears the floor with a flat shoe and keeps a pointed leg on its tip', () => {
  for (const side of [0, 1]) {
    const { root, human } = standingAvatar();
    const rig = new Rig(human);
    const { legs } = new Stance(rig);
    const motion = WeightShift.create(rig, human, root, legs)!;
    const camera = new PerspectiveCamera(45, 1, 0.01, 10);
    camera.position.set(0, 0.85, 2.4);
    const pose = (i: number): LegPose => {
      const p = stepPose(i - 30);
      if (side) p.load *= -1;
      return p;
    };
    const neutral = { rotations: [], hips: new Quaternion(), offset: new Vector3() };
    const sample = { a: neutral, b: neutral, fraction: 0, weight: 1, legAt: pose };
    let peak = 0;
    for (let i = 0; i < 10; i++) motion.advance(null, 1 / 30, undefined, camera, 'idle');
    for (let f = 0; f <= 90; f++) {
      rig.save();
      assert(motion.advance({ ...speechAt(f), duration: 4 }, 1 / 30, sample, camera, 'busy'));
      motion.apply();
      const tip = legs[0].foot;
      tip.update();
      assert.equal(tip.local.angleTo(new Quaternion()), 0);
      const end = new Vector3(0, -0.2, 0).applyQuaternion(tip.world).add(tip.position);
      if (side || f < 40 || f >= 64) assert(Math.abs(end.y) < 1e-6);
      if (!side) peak = Math.max(peak, end.y);
      const shoe = legs[1].foot;
      shoe.update();
      const angle = shoe.world.angleTo(new Quaternion());
      if (!side || f < 40 || f >= 64) assert(angle < 1e-6);
      if (side && f === 51) assert(angle > 0 && angle < STEP_PITCH);
      const toe = new Vector3(0, -0.1, 0.15).applyQuaternion(shoe.world).add(shoe.position);
      assert(toe.y >= 0.1 - 1e-5);
      if (side && f < 40) {
        assert(Math.abs(toe.y - 0.1) < 1e-5);
        assert(Math.abs(toe.z - 0.15) < 1e-5);
      }
    }
    if (!side) assert(peak > 0.01);
  }
});

test('Y respects shoe width and keeps the hips between the ankles on a narrow stance', () => {
  // Стойка 10 см. Предел задаёт ширина стойки, затем край обуви,
  // а при исходном зазоре 5 мм допустим только продольный перенос.
  for (const [shoe, inward] of [
    [0, 0.04],
    [0.06, 0.028],
    [0.095, 0],
  ]) {
    const { root, human, geometry } = standingAvatar();
    human.getNormalizedBoneNode('leftUpperLeg')!.position.x = 0.05;
    human.getNormalizedBoneNode('rightUpperLeg')!.position.x = -0.05;
    geometry.attributes.position.setX(1, -0.1 + shoe);
    root.updateMatrixWorld(true);
    const rig = new Rig(human);
    const { legs } = new Stance(rig);
    const motion = WeightShift.create(rig, human, root, legs)!;
    const camera = new PerspectiveCamera(45, 1, 0.01, 10);
    camera.position.set(0, 0.85, 2.4);
    const legAt = (i: number): LegPose => {
      const p = stepPose(i - 8);
      if (i >= 18) {
        p.span.set(0.06, -0.02, 0.07);
        p.load = -0.02;
        p.mid.x = i < 55 ? 0.4 : -0.4;
      }
      return p;
    };
    const neutral = { rotations: [], hips: new Quaternion(), offset: new Vector3() };
    const sample = { a: neutral, b: neutral, fraction: 0, weight: 1, legAt };
    const shoePosition = legs[1].foot.position;
    for (let f = 0; f < 100; f++) {
      rig.save();
      assert(motion.advance(speechAt(f), 1 / 30, sample, camera, 'busy'));
      motion.apply();
      legs[1].foot.update();
      assert(shoePosition.x <= -0.05 + inward + 1e-6);
      assert(rig.hips.position.x > shoePosition.x && rig.hips.position.x < 0.05);
      if (f === 54) assert(rig.hips.position.x > 0.03);
      if (f === 99) {
        assert(Math.abs(shoePosition.x + 0.05 - inward) < 1e-6);
        assert(shoePosition.z < -0.04);
        assert(rig.hips.position.x < 0);
      }
      rig.restore();
    }
  }
});

test('Each leg uses its own support and rejects an unreliable tip or sole', () => {
  const { root, geometry, human } = standingAvatar();
  const rig = new Rig(human);
  const { legs } = new Stance(rig);
  const measure = (): ReturnType<typeof measureSupport>['supports'] =>
    measureSupport(rig, human, root, legs).supports;
  const [left, right] = measure();
  assert(left.point && Math.abs(left.point.y + 0.2) < 1e-6);
  assert(!right.point);
  // У тестовой подошвы передний край на 15 см впереди лодыжки.
  // При подъёме на 1 см он должен остаться над полом с запасом 2 мм.
  const pitch = right.limitPitch(STEP_PITCH, 0.01);
  assert(pitch > 0 && pitch < STEP_PITCH);
  const gap = 0.11 - 0.1 * Math.cos(pitch) - 0.15 * Math.sin(pitch);
  assert(Math.abs(gap - 0.002) < 1e-5);
  assert.equal(right.limitPitch(STEP_PITCH, 0.03), STEP_PITCH);
  geometry.attributes.position.setZ(0, 0.09);
  assert.equal(measure()[0].point, undefined);
  geometry.attributes.position.setZ(0, 0);
  geometry.attributes.skinWeight.setX(0, 0.8);
  assert.equal(measure()[0].point, undefined);
  geometry.setIndex([0, 1, 2]);
  assert(measure().every((s) => !s.point && s.limitPitch(STEP_PITCH, 0.01) < STEP_PITCH));
});

// Формат блока OpenANI. Перенос корня одинаков для обеих ног и вычитается.
function legBlock(first: number): BodyBlock {
  const poses = new Float32Array(12 * 427);
  for (let i = 0; i < 12; i++) {
    const k = i * 427;
    for (let j = 0; j < 61; j++) poses[k + 183 + j * 4] = 1;
    poses[k] = (first + i) * 0.02;
    for (const leg of [53, 57]) {
      const moved = leg === 53 && first + i >= 10;
      poses.set(
        [
          leg === 57 ? -0.09 : moved ? 0.17 : 0.09,
          moved ? 0.02 : 0,
          0,
          0,
          -0.44,
          0,
          0,
          -0.44,
          0,
          0,
          0,
          0.12,
        ],
        k + leg * 3,
      );
    }
  }
  const rest = poses.slice(0, 427);
  return {
    turnId: 1,
    playEpoch: 0,
    segment: 0,
    first,
    poses,
    rest,
    anchor: rest,
    origin: new Float32Array(3),
    end: null,
  };
}

test('The gesture tail stays available to arms but cannot trigger a new step', (t) => {
  const { human } = standingAvatar();
  const source = bindPlayback(new PoseFilter(new Rig(human)), (send) => {
    send({ ...legBlock(0), end: 10 });
    send({ ...legBlock(12), end: 10 });
    return () => {};
  });
  t.after(() => source.dispose());
  const legAt = source.read(speechAt(0))?.legAt;
  assert(legAt);
  assert(legAt(9));
  assert.equal(legAt(10), undefined);
  assert.equal(legAt(12), undefined);
  assert(source.read({ ...speechAt(12), duration: 10 / 30 }));
});

test('Full-body playback detects a real step from the raw blocks and fades back to stance B on crop', (t) => {
  const { root, hips, spine, human } = standingAvatar();
  const camera = new PerspectiveCamera(45, 1, 0.01, 10);
  camera.position.set(0, 0.85, 2.4);
  let push!: (block: BodyBlock | null) => void;
  const layer = new GestureLayer(
    human,
    (filter) =>
      bindPlayback(filter, (send) => {
        push = send;
        return () => {};
      }),
    root,
  );
  t.after(() => layer.dispose());
  const leftFoot = human.getNormalizedBoneNode('leftFoot')!;
  const base = hips.position.clone();
  function frame(time: SpeechPosition | null): number {
    layer.apply(time, 1 / 30, camera);
    const shift = hips.position.x;
    assert(spine.getWorldQuaternion(new Quaternion()).angleTo(new Quaternion()) < 1e-6);
    if (root.position.y === 0) assert.equal(leftFoot.quaternion.w, 1);
    layer.restore();
    assert(hips.position.equals(base));
    return shift;
  }
  for (let i = 0; i < 240; i++) assert.equal(frame(null), 0);
  const first = legBlock(0);
  assert(readLegPose(first.poses, 10).load > 0.011);
  assert.equal(readLegPose(first.poses, 0).mid.x, readLegPose(first.poses, 9).mid.x);
  push(first);
  push(legBlock(12));
  push(legBlock(24));
  for (let i = 0; i < 19; i++) frame(speechAt(i));
  const full = frame(speechAt(19));
  assert(Math.abs(full) > 0.005);
  root.position.y = -0.16;
  const fading = frame(speechAt(20));
  assert.notEqual(fading, full);
  for (let i = 21; i < 32; i++) frame(speechAt(i));
  push(null);
  for (let i = 0; i < 12; i++) frame(null);
  assert.equal(frame(null), 0);
  root.position.y = 0;
  for (let i = 0; i < 120; i++) assert.equal(frame(null), 0);
  camera.aspect = 0.05;
  camera.updateProjectionMatrix();
  for (let i = 0; i < 12; i++) frame(null);
  assert.equal(frame(null), 0);
});

test('Repeated gestures on a partial skeleton restore the original pose', (t) => {
  const root = new Object3D();
  const nodes = new Map<string, Object3D>();
  function add(name: string, parent: Object3D, x: number, y: number): Object3D {
    const bone = new Object3D();
    bone.position.set(x, y, 0);
    parent.add(bone);
    nodes.set(name, bone);
    return bone;
  }
  const hips = add('hips', root, 0, 1);
  const spine = add('spine', hips, 0, 0.1);
  const head = add('head', spine, 0, 0.4);
  const arm = add('leftUpperArm', spine, 0.12, 0.25);
  const forearm = add('leftLowerArm', arm, 0.24, 0);
  add('leftHand', forearm, 0.19, 0);
  add('rightUpperArm', spine, -0.12, 0.25);
  const human: Humanoid = {
    normalizedHumanBonesRoot: root,
    rawHumanBones: {},
    getNormalizedBoneNode: (name) => nodes.get(name) ?? null,
  };

  // Поза System 1 до жеста уже отличается от нейтральной.
  arm.rotation.z = -0.6;
  head.rotation.x = 0.1;
  const base = [...nodes.values()].map((bone) => ({ bone, rotation: bone.quaternion.clone() }));
  const raised = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), 0.4);
  const layer = new GestureLayer(
    human,
    (filter) => {
      const pose = {
        rotations: filter.joints.map((joint) => (joint.node === arm ? raised : new Quaternion())),
        hips: new Quaternion(),
        offset: new Vector3(),
      };
      return {
        read: (time) => (time ? { a: pose, b: pose, fraction: 0, weight: 1 } : undefined),
        dispose: () => undefined,
      };
    },
    root,
  );
  t.after(() => layer.dispose());

  for (let frame = 0; frame < 5; frame++) {
    layer.apply(
      {
        type: 'position',
        turnId: 1,
        playEpoch: 0,
        segment: 0,
        duration: 1,
        position: frame / 30,
        running: true,
        device: true,
      },
      1 / 30,
      new PerspectiveCamera(),
    );
    assert(arm.rotation.z > -0.59);
    layer.restore();
    for (const { bone, rotation } of base) assert(bone.quaternion.equals(rotation));
  }
});

test('Formants open the mouth during a vowel and return to silence', async (t) => {
  const playback = new LipPlayback();
  const stream = new MouthStream((block) => {
    playback.block = block;
  });
  t.after(() => stream.dispose());

  // 100 мс тишины, 100 мс двух гармоник, ещё 100 мс тишины.
  const rate = 24000;
  const samples = new Float32Array(7200);
  for (let i = 2400; i < 4800; i++) {
    const phase = (2 * Math.PI * i) / rate;
    samples[i] = 0.05 * (Math.sin(720 * phase) + Math.sin(1320 * phase));
  }
  const key = { turnId: 1, playEpoch: 0, segment: 0, duration: samples.length / rate };
  stream.receive({ type: 'samples', turnId: 1, index: 0, rate, samples, offset: 0 });
  stream.receive({ type: 'plan', ...key, index: 0, when: 0, rate, length: samples.length });
  stream.receive({ type: 'end', turnId: 1 });
  await tick();

  function at(position: number): Float32Array {
    const weights = playback.read({
      type: 'position',
      ...key,
      position,
      running: true,
      device: true,
    });
    assert(weights);
    return weights;
  }
  assert(at(0.04).every((w) => w === 0));
  assert(at(0.16).some((w) => w > 0));
  assert(at(0.26).every((w) => w === 0));
  stream.receive({ type: 'cancel', turnId: 1 });
  assert.equal(playback.block, null);
});

test('A partial mouth rig uses the jaw only for missing vowels and ignores hair', () => {
  const scene = new Group();
  const head = new Object3D();
  const jaw = new Object3D();
  jaw.name = 'Jaw';
  scene.add(head);
  head.add(jaw);
  const humanoid = new VRMHumanoid({ head: { node: head }, jaw: { node: jaw } } as VRMHumanBones);
  scene.add(humanoid.normalizedHumanBonesRoot);
  const vrm = { scene, humanoid, meta: { metaVersion: '1' } } as VRM;

  // Единственная гласная на сетке. Для остальных доступна только челюсть.
  const geometry = new BufferGeometry();
  const aa = new Float32BufferAttribute([0, -0.01, 0], 3);
  aa.name = 'aa';
  geometry.morphTargetsRelative = true;
  geometry.morphAttributes.position = [aa];
  const mesh = new Mesh(geometry);
  scene.add(mesh);
  const mouth = new MouthRig(vrm);
  const rest = jaw.quaternion.clone();
  function apply(a: number, i: number): void {
    mouth.restoreNamed();
    mouth.apply(Float32Array.of(a, i, 0, 0, 0));
    humanoid.update();
    mouth.applyNamed();
  }

  apply(1, 0);
  assert.equal(mesh.morphTargetInfluences![0], 1);
  assert(jaw.quaternion.equals(rest));
  apply(0.5, 0.5);
  assert.equal(mesh.morphTargetInfluences![0], 0.5);
  assert(jaw.rotation.x > 0);
  mouth.reset();
  humanoid.update();
  assert.equal(mesh.morphTargetInfluences![0], 0);
  assert(jaw.quaternion.equals(rest));

  jaw.name = 'BangHair2_2';
  assert.equal(new MouthRig(vrm).jaw, undefined);
});
