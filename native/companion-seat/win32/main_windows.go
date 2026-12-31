// Один запрос по stdin даёт один список окон, от передних к задним.
package main

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"syscall"
	"unsafe"
)

const (
	dwmExtendedFrameBounds = 9
	dwmCloaked             = 14
	gwOwner                = 4
)

type monitorInfo struct {
	Size          uint32
	Monitor, Work rect
	Flags         uint32
}

// GUITHREADINFO. Размер HWND зависит от разрядности процесса.
type guiThreadInfo struct {
	Size, Flags                                        uint32
	Active, Focus, Capture, MenuOwner, MoveSize, Caret uintptr
	CaretRect                                          rect
}

var (
	system32          = filepath.Join(os.Getenv("SystemRoot"), "System32")
	user32            = syscall.NewLazyDLL(filepath.Join(system32, "user32.dll"))
	dwm               = syscall.NewLazyDLL(filepath.Join(system32, "dwmapi.dll")).NewProc("DwmGetWindowAttribute")
	setDPI            = user32.NewProc("SetThreadDpiAwarenessContext")
	enumerate         = user32.NewProc("EnumWindows")
	visible           = user32.NewProc("IsWindowVisible")
	iconic            = user32.NewProc("IsIconic")
	zoomed            = user32.NewProc("IsZoomed")
	getPID            = user32.NewProc("GetWindowThreadProcessId")
	getGUIThreadInfo  = user32.NewProc("GetGUIThreadInfo")
	getClass          = user32.NewProc("GetClassNameW")
	getRect           = user32.NewProc("GetWindowRect")
	getStyle          = user32.NewProc("GetWindowLongW")
	getWindow         = user32.NewProc("GetWindow")
	monitorFromWindow = user32.NewProc("MonitorFromWindow")
	getMonitorInfo    = user32.NewProc("GetMonitorInfoW")
)

func fullscreen(hwnd uintptr, frame rect) bool {
	monitor, _, _ := monitorFromWindow.Call(hwnd, 0)
	if monitor == 0 {
		return false
	}
	var info monitorInfo
	info.Size = uint32(unsafe.Sizeof(info))
	ok, _, _ := getMonitorInfo.Call(monitor, uintptr(unsafe.Pointer(&info)))
	return ok != 0 && coversMonitor(frame, info.Monitor)
}

// Проверяем только поток выбранной опоры. Захват мыши в другом окне
// или перемещение самого компаньона не должны влиять на перекрытия.
func inMoveSize(thread, hwnd uintptr) bool {
	if thread == 0 {
		return false
	}
	var info guiThreadInfo
	info.Size = uint32(unsafe.Sizeof(info))
	ok, _, _ := getGUIThreadInfo.Call(thread, uintptr(unsafe.Pointer(&info)))
	return ok != 0 && movingWindow(info.Flags, info.MoveSize, hwnd)
}

func (f filter) read(hwnd uintptr, physical bool, tracked uint32) (surface, bool) {
	var w surface
	shown, _, _ := visible.Call(hwnd)
	if shown == 0 {
		return w, false
	}
	minimized, _, _ := iconic.Call(hwnd)
	if minimized != 0 {
		return w, false
	}

	var pid uint32
	thread, _, _ := getPID.Call(hwnd, uintptr(unsafe.Pointer(&pid)))
	id := uint32(hwnd)
	if !f.accepts(pid, id) {
		return w, false
	}

	var cloaked uint32
	hr, _, _ := dwm.Call(hwnd, dwmCloaked, uintptr(unsafe.Pointer(&cloaked)), unsafe.Sizeof(cloaked))
	if hr == 0 && cloaked != 0 {
		return w, false
	}

	var name [128]uint16
	n, _, _ := getClass.Call(hwnd, uintptr(unsafe.Pointer(&name[0])), uintptr(len(name)))
	if n == 0 {
		return w, false
	}
	class := syscall.UTF16ToString(name[:n])
	if f.ownPopup(pid, class) {
		return w, false
	}
	style, _, _ := getStyle.Call(hwnd, ^uintptr(19)) // GWL_EXSTYLE = -20
	owner, _, _ := getWindow.Call(hwnd, gwOwner)
	maximized, _, _ := zoomed.Call(hwnd)
	keep, normal := classify(class, uint32(style), owner != 0, maximized != 0)
	if !keep {
		return w, false
	}

	// DWM даёт видимую рамку без невидимой зоны ресайза. GetWindowRect
	// годится как запасной вариант только на DPI-aware потоке.
	var frame rect
	hr, _, _ = dwm.Call(hwnd, dwmExtendedFrameBounds, uintptr(unsafe.Pointer(&frame)), unsafe.Sizeof(frame))
	if hr != 0 || !frame.valid() {
		if !physical {
			return w, false
		}
		ok, _, _ := getRect.Call(hwnd, uintptr(unsafe.Pointer(&frame)))
		if ok == 0 || !frame.valid() {
			return w, false
		}
	}
	if normal && physical && fullscreen(hwnd, frame) {
		normal = false
	}
	return surface{
		ID: id, X: frame.Left, Y: frame.Top, Width: frame.Right - frame.Left, Height: frame.Bottom - frame.Top,
		Normal: normal, InMoveSize: id == tracked && normal && inMoveSize(thread, hwnd),
	}, true
}

func main() {
	f, ok := arguments(os.Args[1:])
	if !ok || !filepath.IsAbs(system32) {
		os.Exit(2)
	}
	runtime.LockOSThread()
	physical := false
	if setDPI.Find() == nil {
		// PER_MONITOR_AWARE_V2 (-4), затем PER_MONITOR_AWARE (-3).
		previous, _, _ := setDPI.Call(^uintptr(3))
		if previous == 0 {
			previous, _, _ = setDPI.Call(^uintptr(2))
		}
		physical = previous != 0
	}
	// EnumWindows вызывает callback синхронно. Один callback на весь процесс.
	list := make([]surface, 0, 32)
	var tracked uint32
	collect := syscall.NewCallback(func(hwnd, _ uintptr) uintptr {
		if w, keep := f.read(hwnd, physical, tracked); keep {
			list = append(list, w)
		}
		return 1
	})
	in := bufio.NewScanner(os.Stdin)
	out := json.NewEncoder(os.Stdout)
	for in.Scan() {
		tracked = 0
		if in.Text() != "" {
			id, err := strconv.ParseUint(in.Text(), 10, 32)
			if err != nil {
				return
			}
			tracked = uint32(id)
		}
		list = list[:0]
		success, _, _ := enumerate.Call(collect, 0)
		if success == 0 {
			_ = out.Encode(nil)
			return
		}
		if out.Encode(list) != nil {
			return
		}
	}
}
