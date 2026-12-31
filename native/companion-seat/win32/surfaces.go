package main

import (
	"strconv"
	"strings"
)

type rect struct {
	Left, Top, Right, Bottom int32
}

func (r rect) valid() bool {
	return r.Left < r.Right && r.Top < r.Bottom
}

// В Win32 нижние 32 бита HWND значимы и в 64-битном процессе.
// В main уходят ID, геометрия в физических пикселях и признаки опоры.
type surface struct {
	ID         uint32 `json:"id"`
	X          int32  `json:"x"`
	Y          int32  `json:"y"`
	Width      int32  `json:"width"`
	Height     int32  `json:"height"`
	Normal     bool   `json:"normal"`
	InMoveSize bool   `json:"inMoveSize,omitempty"`
}

func movingWindow(flags uint32, moving, hwnd uintptr) bool {
	const guiInMoveSize = 0x0002
	return flags&guiInMoveSize != 0 && moving != 0 && moving == hwnd
}

type filter struct {
	host      uint32
	companion uint32
	external  bool
	allowed   map[uint32]bool
}

func arguments(args []string) (filter, bool) {
	f := filter{allowed: make(map[uint32]bool)}
	for _, arg := range args {
		if arg == "--include-external" {
			f.external = true
			continue
		}
		value, pid := strings.CutPrefix(arg, "--host-pid=")
		value, companion := strings.CutPrefix(value, "--companion=")
		n, err := strconv.ParseUint(value, 10, 32)
		if err != nil || n == 0 {
			return f, false
		}
		if pid {
			f.host = uint32(n)
		} else if companion {
			f.companion = uint32(n)
		} else {
			f.allowed[uint32(n)] = true
		}
	}
	return f, f.host != 0
}

// Остальные окна Uvi, например чат, перекрывают край наравне с чужими.
func (f filter) accepts(pid, id uint32) bool {
	return pid != 0 && id != 0 && id != f.companion && (f.external || f.allowed[id])
}

// Меню самого компаньона открывается поверх него и не должно его ронять.
func (f filter) ownPopup(pid uint32, class string) bool {
	return pid == f.host && (class == "#32768" || class == "tooltips_class32")
}

const (
	wsExToolWindow = 0x80
	wsExNoActivate = 0x08000000
)

// Меню и панели могут перекрыть край другого окна, но сами не служат опорой.
func classify(class string, style uint32, owned, maximized bool) (visible, normal bool) {
	switch class {
	case "Progman", "WorkerW":
		return false, false
	case "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "#32768", "tooltips_class32":
		return true, false
	}
	return true, !owned && !maximized && style&(wsExToolWindow|wsExNoActivate) == 0
}

func coversMonitor(r, monitor rect) bool {
	return monitor.valid() && r.Left <= monitor.Left+2 && r.Top <= monitor.Top+2 &&
		r.Right >= monitor.Right-2 && r.Bottom >= monitor.Bottom-2
}
