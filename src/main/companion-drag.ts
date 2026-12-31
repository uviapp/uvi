import type { BrowserWindow, Point } from 'electron';
import {
  type AvatarCommand,
  type AvatarInput,
  type AvatarInteraction,
  isAvatarInteraction,
  PULL_THRESHOLD,
} from '../preload/avatar-interaction';
import type { CompanionCursorControl } from './companion-cursor';

export interface InteractionReceiver {
  available(): boolean;
  react(target: AvatarInteraction): void;
}

type Capture = Extract<AvatarInput, { type: 'down' }> & {
  release: () => void;
  position: number[];
  requested: boolean;
  moved: boolean;
  seated: boolean;
  canSit: boolean;
};

// При дробной точке захвата Math.round(-0.5) даёт -0. Electron 39
// отклоняет его в setPosition. Обычные отрицательные координаты допустимы.
export function windowCoordinate(value: number): number {
  const rounded = Math.round(value);
  return Object.is(rounded, -0) ? 0 : rounded;
}

// Единственный захват на окно. Решение «пропустить» необратимо до следующего
// нажатия. При движении используем только текущие экранные DIP из main.
export class CompanionDrag {
  private capture?: Capture;
  private resize?: { id: number; move: (point: Point) => void };
  private sequence = 0;

  constructor(
    private win: Pick<BrowserWindow, 'getPosition' | 'setPosition' | 'getContentBounds'>,
    private cursor: Pick<CompanionCursorControl, 'capturePointer'>,
    private readPoint: () => Point,
    private send: (command: AvatarCommand) => void,
    private receiver: InteractionReceiver,
    private seat?: { readonly seated: boolean; detach(): void; drop(id: number): void },
    private startResize?: (press: Point) => ((point: Point) => void) | undefined,
  ) {}

  input(value: unknown): void {
    if (!value || typeof value !== 'object') return;
    const event = value as AvatarInput;
    const { id } = event;
    if (!Number.isSafeInteger(id) || id < 1) return;
    if (event.type === 'down' || event.type === 'resize') {
      if (id <= this.sequence) return;
      this.sequence = id;
      const { x, y } = event;
      const { width, height } = this.win.getContentBounds();
      if (
        this.capture ||
        this.resize ||
        !Number.isFinite(x) ||
        !Number.isFinite(y) ||
        x < 0 ||
        y < 0 ||
        x >= width ||
        y >= height
      ) {
        this.send({ type: 'finish', id });
        return;
      }
      if (event.type === 'resize') {
        const move = this.startResize?.({ x, y });
        if (!move) return this.send({ type: 'finish', id });
        this.seat?.detach();
        this.resize = { id, move };
        return;
      }
      const { target, silent } = event;
      if (!isAvatarInteraction(target) || typeof silent !== 'boolean') {
        return this.send({ type: 'finish', id });
      }
      const release = this.cursor.capturePointer({ x, y }, (point) => {
        const current = this.capture;
        if (current?.id !== id) return;
        // При быстром движении mouseUp в main опережает pull из страницы.
        // Последняя точка принадлежит этому же захвату. При отмене её нет.
        if (current.target !== 'carry') this.pull(current, point);
        this.finish(true);
      });
      if (!release) return this.send({ type: 'finish', id });
      const seated = !!this.seat?.seated;
      this.seat?.detach();
      this.capture = {
        type: 'down',
        id,
        x,
        y,
        target,
        release,
        position: this.win.getPosition(),
        requested: false,
        moved: false,
        seated,
        canSit: (target === 'carry' || seated) && !silent,
        silent: silent || !this.receiver.available(),
      };
      return;
    }
    if (this.resize?.id === id) {
      if (event.type === 'finish') this.finish();
      else if (event.type === 'move') {
        const point = this.readPoint();
        if (Number.isFinite(point.x) && Number.isFinite(point.y)) this.resize.move(point);
      }
      return;
    }
    const current = this.capture;
    if (!current || id !== current.id) return;
    if (event.type === 'finish') this.finish(event.released === true);
    else if (event.type === 'silence') {
      current.canSit = false;
      this.silence();
    } else if (event.type === 'move' && current.target === 'carry') {
      const point = this.readPoint();
      if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) return;
      current.requested = true;
      this.win.setPosition(
        windowCoordinate(point.x - current.x),
        windowCoordinate(point.y - current.y),
      );
    } else if (event.type === 'pull' && current.target !== 'carry') this.pull(current, event);
  }

  private pull(current: Capture, { x, y }: Point): void {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    if (Math.hypot(x - current.x, y - current.y) >= PULL_THRESHOLD) this.attempt(current);
  }

  moved(): void {
    const current = this.capture;
    if (!current?.requested || current.target !== 'carry') return;
    const [x, y] = this.win.getPosition();
    const [lastX, lastY] = current.position;
    if (x === lastX && y === lastY) return;
    current.position = [x, y];
    current.moved = true;
    this.send({ type: 'move', id: current.id, dx: x - lastX });
    this.attempt(current);
  }

  private attempt(current: Capture): void {
    if (current.silent || current !== this.capture) return;
    this.silence();
    if (this.receiver.available()) this.receiver.react(current.target);
  }

  silence(): void {
    if (this.capture) this.capture.silent = true;
  }

  finish(released = false): void {
    if (this.resize) {
      const { id } = this.resize;
      this.resize = undefined;
      return this.send({ type: 'finish', id });
    }
    const current = this.capture;
    if (!current) return;
    // Быстрый pointerup тоже может опередить событие move окна.
    if (released) this.moved();
    this.capture = undefined;
    current.release();
    this.send({ type: 'finish', id: current.id });
    // Занятость агента, Mute и настройка реплик влияют только на голос.
    // Если компаньона не сдвинули, он садится обратно на прежнее место.
    if (released && current.canSit && (current.moved || current.seated)) {
      this.seat?.drop(current.id);
    }
  }

  reload(): void {
    this.finish();
    this.seat?.detach();
    this.sequence = 0;
  }
}
