package main

import "testing"

func TestMoveSizeBelongsToTheTrackedWindow(t *testing.T) {
	if !movingWindow(0x0003, 42, 42) || movingWindow(0, 42, 42) ||
		movingWindow(0x0002, 43, 42) || movingWindow(0x0002, 0, 0) {
		t.Fatal("only the exact HWND in a move/size loop should match")
	}
}

func TestHostAndFixture(t *testing.T) {
	for _, external := range []bool{false, true} {
		args := []string{"--host-pid=123", "--companion=789", "4294967294"}
		if external {
			args = append(args, "--include-external")
		}
		f, ok := arguments(args)
		if !ok || !f.accepts(123, 4294967294) || f.accepts(123, 789) ||
			f.accepts(123, 456) != external || f.accepts(321, 456) != external || f.accepts(0, 456) || f.accepts(321, 0) {
			t.Fatalf("unexpected selection for %v", args)
		}
	}
	for _, args := range [][]string{{}, {"--include-external"}, {"--host-pid=0"}, {"--host-pid=1", "--companion=0"}, {"--host-pid=1", "4294967296"}} {
		if _, ok := arguments(args); ok {
			t.Fatalf("invalid arguments accepted: %v", args)
		}
	}
}

func TestOnlyOwnMenusAreIgnored(t *testing.T) {
	f := filter{host: 123}
	if !f.ownPopup(123, "#32768") || !f.ownPopup(123, "tooltips_class32") ||
		f.ownPopup(321, "#32768") || f.ownPopup(123, "Chrome_WidgetWin_1") {
		t.Fatal("menus of other apps and Uvi windows must stay in the list")
	}
}

func TestCandidatesAndOcclusion(t *testing.T) {
	for _, tc := range []struct {
		class                       string
		style                       uint32
		owner, max, visible, normal bool
	}{
		{"Chrome_WidgetWin_1", 0, false, false, true, true},
		{"ApplicationFrameWindow", 0, false, false, true, true},
		{"Progman", 0, false, false, false, false},
		{"WorkerW", 0, false, false, false, false},
		{"Shell_TrayWnd", 0, false, false, true, false},
		{"Shell_SecondaryTrayWnd", 0, false, false, true, false},
		{"#32768", 0, false, false, true, false},
		{"tooltips_class32", 0, false, false, true, false},
		{"Panel", wsExToolWindow, false, false, true, false},
		{"Panel", wsExNoActivate, false, false, true, false},
		{"Dialog", 0, true, false, true, false},
		{"Explorer", 0, false, true, true, false},
	} {
		visible, normal := classify(tc.class, tc.style, tc.owner, tc.max)
		if visible != tc.visible || normal != tc.normal {
			t.Errorf("%+v: %v %v", tc, visible, normal)
		}
	}
}

func TestFullscreenOnLeftDisplay(t *testing.T) {
	monitor := rect{-2560, -240, 0, 1200}
	if !coversMonitor(rect{-2558, -238, -2, 1198}, monitor) ||
		coversMonitor(rect{-2500, -100, 0, 1200}, monitor) ||
		coversMonitor(monitor, rect{}) || (rect{0, 0, 0, 1}).valid() {
		t.Fatal("incorrect monitor coverage")
	}
}
