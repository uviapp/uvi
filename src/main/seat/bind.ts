import type { BrowserWindow, Screen } from 'electron';
import type { SeatEdges } from '../../preload/avatar-interaction';
import type { WindowsCompanionPosition } from '../companion-position';
import { SeatController } from './controller';
import { seatScreen, windowFeed } from './windows';

// BrowserWindow.id локален для Electron. Core Graphics нужен CGWindowID,
// Win32 — младшие 32 бита HWND, X11 — 32-битный XID.
export function seatWindowId(
  win: Pick<BrowserWindow, 'getNativeWindowHandle' | 'getMediaSourceId'>,
): number {
  return process.platform === 'win32' || process.platform === 'linux'
    ? win.getNativeWindowHandle().readUInt32LE(0)
    : Number(win.getMediaSourceId().split(':')[1]);
}

export function seatWindowArgs(
  ids: number[],
  includeExternal: boolean,
  companionId?: number,
): string[] {
  const args = process.platform === 'darwin' ? [] : [`--host-pid=${process.pid}`];
  // Из своих окон исключаем только компаньона: чат может закрыть край.
  if (process.platform !== 'darwin' && companionId) args.push(`--companion=${companionId}`);
  if (includeExternal) args.push('--include-external');
  const allowed = ids.filter((id) => Number.isSafeInteger(id) && id > 0);
  if (!includeExternal && !allowed.length) throw new Error('Missing test window ID');
  return args.concat(allowed.map(String));
}

// Привязка живёт ровно столько, сколько окно. Путь и аргументы определяет
// main. Renderer может прислать только проекцию своего аватара.
export function bindWindowSeat(
  win: BrowserWindow,
  path: string,
  screen: Pick<Screen, 'getAllDisplays' | 'screenToDipRect' | 'screenToDipPoint'>,
  notify: (id: number | null, edges?: SeatEdges) => void,
  home: BrowserWindow | null,
  options: { includeExternal?: boolean; position?: WindowsCompanionPosition } = {},
): SeatController {
  const page = win.webContents;
  const args = seatWindowArgs(
    home ? [seatWindowId(home)] : [],
    options.includeExternal ?? true,
    process.platform === 'darwin' ? undefined : seatWindowId(win),
  );
  const feed = windowFeed(path, args, seatScreen(screen));
  const seat = new SeatController(
    options.position ?? win,
    (fullDisplay) => screen.getAllDisplays().map((d) => (fullDisplay ? d.bounds : d.workArea)),
    feed,
    notify,
    process.platform === 'win32',
  );
  page.ipc.on('companion:seatProbe', (event, value: unknown) => {
    if (!page.isDestroyed() && event.senderFrame === page.mainFrame) seat.setProbe(value);
  });
  const reset = (): void => seat.setProbe(null);
  const detach = (): void => seat.detach();
  page.on('did-start-loading', reset);
  page.on('render-process-gone', reset);
  win.on('hide', detach);
  win.on('minimize', detach);
  win.on('will-resize', detach);
  win.on('close', reset);
  win.once('closed', reset);
  return seat;
}
