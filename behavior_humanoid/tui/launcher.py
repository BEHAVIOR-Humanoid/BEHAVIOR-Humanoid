from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import termios
import textwrap
import time
import tty

from ..config import bhddl_problem, missing_teleop_assets, setup_bhddl_imports
from . import download
from .commands import BH, POLICIES, Command, bh_ready, child_env, installation, policy_installation, teleop_ready

UTF8 = sys.stdout.encoding.lower().replace("-", "") == "utf8"
TRUECOLOR = os.getenv("COLORTERM", "").lower() in ("truecolor", "24bit")
COLOR = UTF8 and "NO_COLOR" not in os.environ and (TRUECOLOR or "256color" in os.getenv("TERM", ""))
if COLOR:
    from . import splash

    MINT, CREAM, DIM, RULE, INK, ERROR = (splash.fg(c, TRUECOLOR)
                                          for c in ("71f6d0", "fbf6de", "94afbc", "365260", "09161e", "ef816d"))
    BASE, HIGHLIGHT = splash.bg("09161e", TRUECOLOR), splash.bg("71f6d0", TRUECOLOR)
    BOLD, RESET = "\033[1m", "\033[0m"
else:
    MINT = CREAM = DIM = RULE = INK = ERROR = BASE = HIGHLIGHT = BOLD = RESET = ""


def catalog():
    setup_bhddl_imports()
    if sys.version_info >= (3, 10):
        from bhddl import list_scenes, list_tasks
        return {scene: list_tasks(scene) for scene in list_scenes()}

    # Older system Python can use the parser but cannot run the package
    # initializer, which imports the catalog's Python 3.10 annotations.
    from importlib.util import find_spec, module_from_spec
    sys.modules.setdefault("bhddl", module_from_spec(find_spec("bhddl")))
    path = Path(os.environ["BH_ROOT"]) / "bhddl/bhddl/task_to_scene_mapping.json"
    tasks = json.loads(path.read_text())["task_to_scene_mapping"]
    return {scene: sorted(a for a in tasks if tasks[a] == scene) for scene in sorted(set(tasks.values()))}


MAIN, SCENES, TASKS = "MAIN MENU", "01 / SCENE SELECT", "02 / TASK SELECT"
TELEOP, INSTALL, CHECK, EXIT = "Teleoperation", "Install Environment", "Environment Check", "Exit"
DOWNLOAD, ASSETS, DATASET = "Download", "Simulation Assets", "Training Dataset"
DOWNLOAD_ITEMS = {ASSETS: "Scenes, objects and SONIC", DATASET: "LeRobot demonstrations"}
HF_HELP = ["Cannot find hf. Install the Hugging Face CLI on PATH with",
           "python3 -m pip install -U huggingface_hub"]
SINGLE, ENTIRE, FULL = "Single Task", "Entire Scene", "Full Dataset"
MAIN_ITEMS = [TELEOP, DOWNLOAD, INSTALL, CHECK, EXIT]
SIMULATOR, POLICY = "Simulator", "Policy"
INSTALL_ITEMS = {SIMULATOR: "MuJoCo, Isaac Sim & Teleoperation", POLICY: "Training & Inference"}
MODELS = "POLICY / SELECT MODEL"
MODEL_ITEMS = {name if UTF8 else name.replace("π", "pi").replace("Ψ₀", "Psi0"): name for name in POLICIES}
DOCTOR_MODES = ("teleop", "isaac", "mujoco", "core")
MIN_WIDTH, MIN_HEIGHT = 20, 6


@dataclass
class Menu:
    title: str
    items: list
    scene: str = ""
    index: int = 0
    context: str = ""
    setup: tuple[str, ...] = ()

    @property
    def selected(self):
        return self.items[self.index]


@dataclass
class Editor:
    title: str
    text: str
    index: int

    def edit(self, key):
        i = self.index
        if key == "clear":
            self.text, self.index = "", 0
        elif key == "backspace" and i:
            self.text, self.index = self.text[:i - 1] + self.text[i:], i - 1
        elif key == "delete":
            self.text = self.text[:i] + self.text[i + 1:]
        elif key in ("left", "right", "home", "end"):
            self.index = {"left": max(0, i - 1), "right": min(len(self.text), i + 1),
                          "home": 0, "end": len(self.text)}[key]
        elif isinstance(key, tuple):
            text = key[1]
            self.text, self.index = self.text[:i] + text + self.text[i:], i + len(text)
        elif len(key) == 1 and key.isprintable():
            self.text, self.index = self.text[:i] + key + self.text[i:], i + 1


@dataclass
class Report:
    title: str
    lines: list
    index: int = 0
    commands: tuple[Command, ...] = ()
    allow_scenes: bool = False

    def __post_init__(self):
        unsafe = r"[\x00-\x1f\x7f-\x9f]" if UTF8 else r"[^ -~]"
        self.lines = [re.sub(unsafe, "?", line) for line in self.lines]


@lru_cache()
def definition(activity):
    from bhddl.parsing import parse_problem

    try:
        problem = bhddl_problem("bh")
    except SystemExit as exc:
        raise ValueError(str(exc)) from None
    _, objects, _, goals = parse_problem(activity, problem, "mujoco")
    return problem, objects, goals


def stage_count(goal):
    from bhddl.validation import render

    # Optional objects can make a stage vacuous after layout sampling.
    prefix = "up to " if "(absent " in render(goal) else ""
    count = len(goal) - 1
    return f"{prefix}{count} stage" + ("s" if count != 1 else "")


@lru_cache()
def stage_preview_or_empty(activity):
    try:
        _, _, goals = definition(activity)
        return next((stage_count(g) for g in goals if g[0] == "seq"), "")
    except Exception:
        return ""


def object_names(text):
    return re.sub(r"([\w-]+)\.n\.01(?:_(\d+))?\b",
                  lambda m: m[1].replace("_", " ") + (" #" + m[2] if m[2] else ""), text)


def task_info(scene, activity):
    try:
        from bhddl.validation import render
        problem, objects, goals = definition(activity)
    except Exception as exc:
        return Report("TASK INFO", [f"Cannot load {activity}", str(exc)])

    counts = ", ".join(f"{object_names(name)} x{len(ids)}" for name, ids in objects.items())
    lines = [f"{activity} ({scene}), problem {problem}", "", "Objects", counts, ""]
    extra = []
    for goal in goals:
        if goal[0] != "seq":
            extra.append(object_names(render(goal)))
            continue
        lines.append(f"Goals  /  Substages in order (seq, {stage_count(goal)})")
        for n, step in enumerate(goal[1:], 1):
            text = render(step)
            optional = "[layout dependent] " if "(absent " in text else ""
            if step[0] in ("and", "or"):
                group = "All of" if step[0] == "and" else "Any of"
                lines.append(f"{n:2}. {optional}{group}")
                lines.extend(f"     {object_names(render(branch))}" for branch in step[1:])
            else:
                lines.append(f"{n:2}. {optional}{object_names(text)}")
    if extra:
        lines.extend(["", "Additional goals", *extra])
    return Report("TASK INFO", lines)


def read_key(timeout, editing=False):
    def read(wait):
        if not select.select([0], [], [], wait)[0]:
            return None
        char = os.read(0, 1)
        if char == b"\x03":
            raise KeyboardInterrupt
        if char in (b"", b"\x04"):
            raise SystemExit(0)
        return char

    char = read(timeout)
    if char in (b"\r", b"\n"):
        # Don't let a CRLF pair or queued Enters select the next screen too.
        termios.tcflush(0, termios.TCIFLUSH)
        return "enter"
    if char == b"\x1b":
        prefix = read(0.08)
        if prefix is None:
            return "esc"
        if prefix in (b"[", b"O"):
            code = b""
            while True:
                part = read(0.08)
                if not part:
                    return None
                code += part
                if b"@" <= part <= b"~":
                    break
            if code == b"200~":
                pasted = bytearray()
                while not pasted.endswith(b"\x1b[201~"):
                    part = read(0.25)
                    if not part:
                        return None
                    pasted += part
                if editing:
                    raw = pasted[:-6].decode("utf-8" if UTF8 else "ascii", errors="ignore")
                    return "paste", "".join(c for c in raw if c.isprintable())
                return None
            return {b"A": "up", b"B": "down", b"C": "right", b"D": "left", b"H": "home",
                    b"F": "end", b"3~": "delete", b"5~": "pgup", b"6~": "pgdn"}.get(code)
    elif char and editing:
        if char in (b"\x7f", b"\x08"):
            return "backspace"
        if char == b"\x15":
            return "clear"
        if UTF8 and char >= b"\xc2":
            for _ in range(1 + (char >= b"\xe0") + (char >= b"\xf0")):
                char += read(0.08) or b""
        return char.decode("utf-8" if UTF8 else "ascii", errors="ignore")
    elif char in (b"q", b"Q"):
        raise SystemExit(0)
    elif char in (b"i", b"I"):
        return "info"
    elif char in (b"y", b"Y"):
        return "confirm"
    elif char in (b"c", b"C"):
        return "continue"
    return None


def size():
    columns, rows = os.get_terminal_size(1)
    return (columns or 80) - 1, rows or 24


def draw(rows):
    # Leave the last column unused to avoid automatic line wrap.
    sys.stdout.write("\033[H" + (BASE + "\033[K\r\n").join(rows) + BASE + "\033[J" + RESET)
    sys.stdout.flush()


def intro(tasks):
    start = time.monotonic()
    total = sum(map(len, tasks.values()))
    while True:
        elapsed = time.monotonic() - start
        if elapsed >= 2:
            return
        width, height = size()
        if COLOR:
            rows = splash.frame(width, height, elapsed / 2, scene_count=len(tasks) or None,
                                task_count=total, truecolor=TRUECOLOR)
        else:
            lines = ["BEHAVIOR HUMANOID", "WHOLE-BODY TELEOPERATION", "Enter Skip"]
            rows = [""] * max(0, (height - len(lines)) // 2)
            rows.extend(line[:width].center(width) for line in lines)
        draw(rows[:height])
        if read_key(0.05 if COLOR else 0.25) in ("enter", "esc"):
            return


@lru_cache()
def scene_art(scene):
    """A 10-column G1 with a small landmark for the selected scene."""
    if scene == "House":
        building = [
            "       ++", "     ++++++", "   ++++++++++", " ++++++++++++++",
            "  ############", "  #**######**#", "  ####_oo_####", "  ####_oo_####",
        ]
    elif scene == "Office":
        building = [
            "         ___", "     ++++++++++", "      ########",
            "      #*_#_#_#", "      #_#_#*##", "      #_#*#_##",
            "   ___#*#_#_##", "   ###########", "   ###___oo___", "   ###___oo___",
        ]
    elif scene == "Warehouse":
        building = [
            "      *oo*", "      #__#", "    *oo**oo*", "    #__##__#",
            "  *oo**oo**oo*", "  #__##__##__#",
        ]
    else:
        stripe = "r" if scene == "Restaurant" else "+"
        building = [
            "   " + ("*" if stripe == "r" else "+") * 10,
            "  " + (stripe * 2 + "ww") * 3,
            "  " + (stripe * 2 + "ww") * 3,
            "   ##########", "   #++++##oo#", "   #######oo#",
        ]
    palette = {"#": "203e4b", "_": "365260", "o": "62818f", "+": "43b7ad",
               "*": "f7d487", "r": "ef816d", "w": "fbf6de"}
    blocks = {k: splash.fg(v, TRUECOLOR) + "█" for k, v in palette.items()}
    skyline = [""] * (11 - len(building)) + building
    blocks["."] = MINT + "✦"
    skyline[1] = "." + skyline[1][1:]
    rows = []
    for robot, landmark in zip(splash.portrait(truecolor=TRUECOLOR), skyline):
        rows.append(robot + BASE + " " + "".join(blocks.get(c, c) for c in landmark))
    return rows + [RULE + "▀" * 26]


def menu_rows(page, tasks, lines, top, bottom, w, width):
    h = len(lines)
    items, index = page.items, page.index
    choose_scene = page.title == SCENES
    scene = page.selected if choose_scene else page.scene
    # Reserve enough lines for the exact ID even when several tasks have
    # the same prefix. Keep the list stationary as the selection changes.
    if page.title == TASKS:
        longest = max(map(len, items))
        bottom = max(top + 2, bottom - (longest + w - 1) // w)
        activity = items[index]
        command = f"./bh teleop -a {activity}"
        text = command if len(command) <= w else activity
        y = bottom - int(bottom - top >= 9)
        for i in range(0, min(len(text), (h - 1 - y) * w), w):
            lines[y + i // w] = DIM + text[i:i + w]

    room = bottom - top
    count = min(len(items), room - 1)
    if page.title in (SCENES, TASKS):
        count = min(5, count)
    first = min(max(0, index - count // 2), len(items) - count)
    step = 2 if room >= max(14, 2 * count + 1) else 1
    title_y = top + max(0, (room - count * step - 1) // 2)
    title = page.title
    heading = title[:2] + CREAM + title[2:w] if page.title in (SCENES, TASKS) else title[:w]
    lines[title_y] = BOLD + MINT + heading
    if page.scene and w > len(title) + len(scene):
        lines[title_y] += MINT + scene.rjust(w - len(title))

    art = scene_art(scene) if choose_scene and COLOR and w >= 61 and h >= 17 else []
    list_width = w - 30 if art else w
    for offset, name in enumerate(items[first:first + count]):
        label, detail = name, ""
        setup = name in page.setup
        if page.title == MAIN:
            if setup:
                detail = "Needs hf" if name == DOWNLOAD else "Install"
            elif name == TELEOP:
                detail = f"{sum(map(len, tasks.values()))} tasks" if tasks else "Unavailable"
            elif name == DOWNLOAD:
                detail = "Hugging Face"
            elif name == CHECK:
                detail = f"./bh doctor --mode {page.context}"
        elif page.title == DOWNLOAD.upper():
            detail = DOWNLOAD_ITEMS[name]
        elif page.title == INSTALL.upper():
            detail = INSTALL_ITEMS[name]
        elif choose_scene:
            detail = f"{len(tasks[name])} tasks"
        elif page.scene:
            label, detail = name.replace("_", " ").capitalize(), stage_preview_or_empty(name)
        selected = first + offset == index
        marker = (" ▶ " if UTF8 else " > ") if selected else "   "
        if setup:
            style = MINT if selected else DIM
            if list_width < len(label) + len(detail) + 5:
                detail = "*"
            else:
                detail += " "
            row = style + marker + DIM + label + detail.rjust(list_width - len(label) - 3)
            lines[title_y + (offset + 1) * step] = row
            continue
        if len(label) + len(detail) + 6 > list_width:
            detail = ""
        if len(label) > list_width - 4:
            label = label[:list_width - 7] + "..."
        style = HIGHLIGHT + INK + BOLD if selected else CREAM
        row = style + marker + label.ljust(list_width - len(detail) - 4)
        lines[title_y + (offset + 1) * step] = row + ("" if selected else DIM) + detail + " "

    if art:
        for i, row in enumerate(art, (h - len(art)) // 2):
            lines[i] += RESET + BASE + f"\033[K\033[{(width - w) // 2 + w - 25}G" + row

    return f"{index + 1:02} / {len(items):02}"


def screen(width, height, page, tasks, checking=False):
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        return ["Resize  q Quit"[:width]]

    w = min(88, width - 4 if width >= 44 else width)
    h = min(23, height)
    lines = [""] * h
    top, bottom = (2, h - 2) if h >= 14 else (0, h - 1)
    if h >= 14:
        brand = "BEHAVIOR HUMANOID"
        lines[0] = MINT + "$ " + CREAM + "./bh" + BOLD + brand.rjust(w - 6) if w >= 24 else brand
        lines[1] = lines[-2] = RULE + ("─" if UTF8 else "-") * w

    arrows = "↑↓" if UTF8 else "Up/Dn"
    if isinstance(page, Editor):
        y = h // 2
        i = page.index
        start = max(0, i - w + 4)
        cursor = page.text[i:i + 1] or " "
        lines[y - 2] = BOLD + MINT + page.title[:w]
        lines[y] = (CREAM + page.text[start:i] + HIGHLIGHT + INK + cursor + RESET + BASE + CREAM
                    + page.text[i + 1:start + w - 1])
        if not COLOR:
            lines[y + 1] = " " * (i - start) + "^"
        hints, short, counter = "Enter Save   Ctrl-U Clear   Esc Cancel", "Enter Save Esc Back", ""
    elif isinstance(page, Report):
        rows = []
        for line in page.lines:
            if line.startswith(("ERROR ", "Failed ", "Cannot ")):
                style = ERROR
            elif line.startswith(("OK ", "Passed ", "Running ", "Objects", "Goals ", "Additional goals")):
                style = MINT
            else:
                style = CREAM
            if page.title == "DOWNLOAD COMPLETE" and line.startswith("/"):
                rows.extend(style + line[i:i + w] for i in range(0, len(line), w))
            else:
                indent = "     " if line.startswith("     ") else "    "
                rows.extend(style + row for row in textwrap.wrap(line, w, subsequent_indent=indent) or [""])
        room = bottom - top - 1
        page.index = max(0, min(page.index, len(rows) - room))
        visible = rows[page.index:page.index + room]
        lines[top] = BOLD + MINT + page.title[:w]
        lines[top + 1:top + 1 + len(visible)] = visible
        counter = f"{page.index + 1}-{page.index + len(visible)} / {len(rows)}"
        hints = f"{arrows} Scroll   PgUp/PgDn   Esc Back   q Quit"
        short = f"{arrows} Esc Back q"
        if checking:
            hints = short = "Esc Cancel   q Quit"
            if page.title == "DOWNLOADING":
                hints = "Esc or Ctrl-C Cancel   q Quit"
                short = "Esc or Ctrl-C Cancel"
            counter = ""
        elif page.commands:
            hints = f"y Confirm   {arrows} Scroll   Esc Cancel   q Quit"
            short = "y Confirm Esc Cancel"
        if page.allow_scenes:
            hints = "c Scenes   " + hints
            short = ("y Yes " if page.commands else "") + "c Scenes Esc"
    else:
        counter = menu_rows(page, tasks, lines, top, bottom, w, width)
        info = "I Info   " if page.title == TASKS else ""
        back = "Esc Back   " if page.title != MAIN else ""
        action = "Launch" if page.title == TASKS else "Select"
        if page.selected in page.setup:
            action = "Select" if page.selected == DOWNLOAD else "Install"
        hints = f"{arrows} Move   Enter {action}   {info}{back}q Quit"
        if page.title == MAIN and page.selected == CHECK:
            hints = f"{arrows} Move   Left/Right Mode   Enter Check   q Quit"
        short = f"{arrows} Enter {info.strip()} Esc q" if info else f"{arrows} Enter Esc q"
        if page.setup and w < len(TELEOP) + len("Install") + 5:
            short = "* Setup needed    q"
        elif page.selected in page.setup:
            short = f"{arrows} Enter {action} q"
        if len(short) > w:
            short = "Enter I Info Esc q"
    if len(hints) + len(counter) >= w:
        hints = short
    lines[-1] = DIM + hints[:w] + (counter.rjust(w - len(hints)) if len(hints) + len(counter) < w else "")
    margin = " " * ((width - w) // 2)
    return [""] * ((height - h) // 2) + [BASE + margin + row + RESET for row in lines]


def output_lines(output):
    text = output.decode("utf-8", errors="replace")
    return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text).splitlines()


def check(command, title, lines, progress=False):
    start = time.monotonic()
    output = bytearray()
    last = None
    try:
        with subprocess.Popen(command.argv, cwd=command.cwd, env=command.env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              start_new_session=True) as child:
            try:
                while True:
                    dimensions = size()
                    elapsed = int(time.monotonic() - start)
                    if (dimensions, elapsed) != last:
                        running = [f"Running {lines[0]} ... {elapsed}s"]
                        if progress:
                            running.extend(output_lines(output)[-6:])
                        draw(screen(*dimensions, Report(title, running), {}, checking=True))
                        last = dimensions, elapsed
                    ready = select.select([0, child.stdout], [], [], 0.1)[0]
                    if 0 in ready and read_key(0) == "esc":
                        return False, None
                    if child.stdout in ready:
                        chunk = os.read(child.stdout.fileno(), 65536)
                        if chunk:
                            output.extend(chunk)
                            if progress:
                                del output[:-65536]
                        elif child.poll() is not None:
                            break
                        elif read_key(0.1) == "esc":
                            return False, None
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
    except OSError as exc:
        return False, Report(title, [f"Failed to run {command.argv[0]}: {exc}", *lines])

    result = "Passed" if not child.returncode else f"Failed (exit {child.returncode})"
    checks = output_lines(output)
    if child.returncode and "Traceback (most recent call last):" in checks:
        checks = checks[-1:]
    return child.returncode == 0, Report(title, [result, *lines, "", *checks])


def setup_page(tasks):
    try:
        command, lines = installation()
        report = Report("CONFIRM SIMULATOR", lines, commands=(command,))
    except (ValueError, OSError) as exc:
        report = Report("SET UP SIMULATOR", [f"Cannot continue: {exc}"])
    if tasks and bh_ready() and not teleop_ready():
        report.allow_scenes = True
        report.lines.append("Already set up PICO? Press c to continue to scene selection.")
    return report


def select_item(page, tasks, error):
    name = page.selected
    if page.title == SCENES:
        return Menu(TASKS, tasks[name], name)
    if page.title == DOWNLOAD.upper():
        if name == ASSETS:
            return download_assets()
        try:
            return download_dataset()
        except KeyboardInterrupt:
            return Report("DOWNLOAD STOPPED", ["Download cancelled."])
        except (ValueError, OSError) as exc:
            return Report("DOWNLOAD STOPPED", [str(exc), "Press Esc and retry Training Dataset."])
    if name == DOWNLOAD:
        return Menu(DOWNLOAD.upper(), list(DOWNLOAD_ITEMS))
    if name == INSTALL:
        return Menu(INSTALL.upper(), list(INSTALL_ITEMS))
    if page.title == INSTALL.upper():
        return setup_page(tasks) if name == SIMULATOR else Menu(MODELS, list(MODEL_ITEMS))
    if page.title == MODELS:
        commands, lines = policy_installation(MODEL_ITEMS[name])
        return Report("CONFIRM POLICY", [name, *lines], commands=commands)
    if name == TELEOP:
        if name in page.setup:
            return setup_page(tasks)
        return Report("TELEOPERATION", [error]) if error else Menu(SCENES, list(tasks))
    if name == CHECK:
        flags = ("doctor", "--mode", page.context)
        _, report = check(Command((sys.argv[1], *flags), BH, child_env()),
                          "ENVIRONMENT CHECK", ["./bh " + " ".join(flags)])
        return report


def prompt(page, tasks=None):
    if isinstance(page, Report) and page.commands:
        termios.tcflush(0, termios.TCIFLUSH)
    last = None
    while True:
        width, height = size()
        if (width, height, page.index) != last:
            draw(screen(width, height, page, tasks))
            last = width, height, page.index
        key = read_key(0.25, isinstance(page, Editor))
        if key == "esc":
            return key
        if not key or width < MIN_WIDTH or height < MIN_HEIGHT:
            continue
        if isinstance(page, Editor):
            if key == "enter":
                return key
            page.edit(key)
            last = None
        elif isinstance(page, Report):
            if (key == "confirm" and page.commands) or (key == "continue" and page.allow_scenes):
                return key
            step = min(height, 23) - (5 if height >= 14 else 2)
            if key in ("home", "end"):
                page.index = 0 if key == "home" else sys.maxsize
            else:
                page.index += {"up": -1, "down": 1, "pgup": -step, "pgdn": step}.get(key, 0)
        elif key in ("up", "down"):
            page.index = (page.index + (1 if key == "down" else -1)) % len(page.items)
        elif key in ("left", "right") and page.title == MAIN and page.selected == CHECK:
            i = DOCTOR_MODES.index(page.context)
            page.context = DOCTOR_MODES[(i + (1 if key == "right" else -1)) % len(DOCTOR_MODES)]
            last = None
        elif key == "enter" or (key == "info" and page.title == TASKS):
            return key


def download_space(root):
    lines = [f"Download root  {root}"]
    try:
        parent = next(p for p in (root, *root.parents) if p.exists())
        lines.append(f"Free space  {shutil.disk_usage(parent).free / 2**30:.2f} GiB")
    except OSError:
        pass
    return lines


def download_review(plan, scope):
    total = sum(plan.files.values())
    lines = [scope + ("  " + plan.target if plan.target else ""),
             f"{len(plan.files):,} files, {total:,} bytes ({total / 2**30:.2f} GiB) including cached files.",
             *download_space(plan.root)]
    if plan.target is None:
        lines.append("Full Dataset requires typing ALL after y.")
    return Report("CONFIRM DOWNLOAD", [*lines, "", shlex.join(plan.command.argv)], commands=(plan.command,))


def confirm_download(snapshot, hf, scope, target):
    root = Editor("EDIT DOWNLOAD ROOT", download.DEFAULT_ROOT, len(download.DEFAULT_ROOT))
    while prompt(root) == "enter":
        try:
            plan = snapshot.plan(hf, target, root.text)
        except (ValueError, OSError, RuntimeError) as exc:
            prompt(Report("INVALID DOWNLOAD ROOT", [str(exc)]))
            continue
        review = download_review(plan, scope)
        while prompt(review) == "confirm":
            if target is not None:
                return plan
            gate = Editor("TYPE ALL TO DOWNLOAD FULL DATASET", "", 0)
            while prompt(gate) == "enter":
                if gate.text == "ALL":
                    return plan
                gate = Editor("TRY AGAIN / TYPE ALL TO DOWNLOAD FULL DATASET", "", 0)


def download_assets(missing=()):
    lines = []
    if missing:
        lines = ["Missing or empty simulation assets", *map(str, missing),
                 "Use Download > Simulation Assets or fix the paths above."]
    hf = download.hf_cli()
    if not hf:
        return Report(ASSETS.upper(), [*lines, *HF_HELP])

    command = download.asset_command(hf)
    target = download.ASSET_ROOT.resolve()
    override = os.getenv("BHDDL_ASSET_ROOT")
    notes = []
    if override and Path(override).resolve() != target:
        notes.append(f"Scenes still load from BHDDL_ASSET_ROOT={override}.")
    lines.extend([f"{download.ASSET_REPO}  (about 5.5 GB)", *download_space(target),
                  "This may replace changed files. Path overrides stay unchanged.", *notes,
                  "For private or gated access, run hf auth login in your shell first.", "", shlex.join(command.argv)])
    try:
        if prompt(Report("CONFIRM " + ASSETS.upper(), lines, commands=(command,))) != "confirm":
            return
        ok, report = check(command, "DOWNLOADING", [ASSETS], progress=True)
    except KeyboardInterrupt:
        ok, report = False, None
    if not ok:
        lines = ["Check access with hf auth whoami.", *report.lines] if report else ["Download cancelled."]
        return Report("DOWNLOAD STOPPED", [*lines, "Retry to reuse cached files."])
    missing = download.missing_assets()
    if missing:
        return Report("DOWNLOAD STOPPED", ["Incomplete download. Retry Simulation Assets.", *map(str, missing)])
    return Report("DOWNLOAD COMPLETE", [ASSETS, str(target), *notes, "Press Esc to return."])


def download_dataset():
    hf = download.hf_cli()
    if not hf:
        return Report(DATASET.upper(), HF_HELP)
    draw(screen(*size(), Report(DATASET.upper(), ["Loading Hugging Face catalog ..."]), {}))
    snapshot = download.fetch()
    scope = Menu(DATASET.upper(), [SINGLE, ENTIRE, FULL])
    stack = [scope]
    while stack:
        page = stack[-1]
        if prompt(page) == "esc":
            stack.pop()
        elif page is scope and scope.selected != FULL:
            stack.append(Menu("DOWNLOAD / SCENE", snapshot.scenes))
        elif page.title == "DOWNLOAD / SCENE" and scope.selected == SINGLE:
            tasks = [task.split("/")[1] for task in snapshot.tasks if task.startswith(page.selected + "/")]
            stack.append(Menu("DOWNLOAD / TASK / " + page.selected, tasks, context=page.selected))
        else:
            target = None if page is scope else "/".join(filter(None, [page.context, page.selected]))
            plan = confirm_download(snapshot, hf, scope.selected, target)
            if plan:
                break
    else:
        return

    ok, report = check(plan.command, "DOWNLOADING", [plan.target or FULL], progress=True)
    if not ok:
        lines = report.lines if report else ["Download cancelled."]
        return Report("DOWNLOAD STOPPED", [*lines, "Retry with the same root to reuse cached files."])
    plan.verify()
    target = plan.root / plan.target if plan.target else plan.root
    return Report("DOWNLOAD COMPLETE", [DATASET, str(target), "Press Esc to return."])


def choose(tasks, error):
    intro(tasks)
    index = 0 if bh_ready() else MAIN_ITEMS.index(INSTALL)
    setup = () if teleop_ready() else (TELEOP,)
    if not download.hf_cli():
        setup += (DOWNLOAD,)
    stack = [Menu(MAIN, MAIN_ITEMS, index=index, context=DOCTOR_MODES[0], setup=setup)]
    while stack:
        page = stack[-1]
        key = prompt(page, tasks)
        if key == "esc":
            stack.pop()
        elif isinstance(page, Report):
            if key == "confirm":
                return page.commands
            stack.append(Menu(SCENES, list(tasks)))
        elif key == "info":
            stack.append(task_info(page.scene, page.selected))
        elif page.title == MAIN and page.selected == EXIT:
            return None
        else:
            try:
                if page.title == TASKS:
                    missing = missing_teleop_assets(page.scene)
                    if not missing:
                        return (Command((sys.argv[1], "teleop", "-a", page.selected), BH, child_env()),)
                    next_page = download_assets(missing)
                else:
                    next_page = select_item(page, tasks, error)
            except (ValueError, OSError, RuntimeError) as exc:
                next_page = Report(page.title, [f"Cannot continue: {exc}"])
            if next_page:
                stack.append(next_page)


def main():
    try:
        tasks = catalog()
        if not tasks or not all(tasks.values()):
            raise ValueError("empty BHDDL task catalog")
        if not all(name.isprintable() for scene, names in tasks.items() for name in [scene, *names]):
            raise ValueError("invalid BHDDL task or scene name")
        error = None
    except Exception as exc:
        tasks, error = {}, f"Cannot load BHDDL task catalog: {exc}"
    original = termios.tcgetattr(0)
    try:
        tty.setraw(0)
        print("\033[?1049h\033[?25l\033[?2004h", end="", flush=True)
        commands = choose(tasks, error)
    finally:
        try:
            print(RESET + "\033[?2004l\033[?25h\033[?1049l", end="", flush=True)
        finally:
            termios.tcsetattr(0, termios.TCSAFLUSH, original)
    if commands:
        for command in commands[:-1]:
            result = subprocess.run(command.argv, cwd=command.cwd, env=command.env)
            if result.returncode:
                print(f"Failed (exit {result.returncode}) {shlex.join(command.argv)}", file=sys.stderr)
                sys.exit(result.returncode)
        command = commands[-1]
        os.chdir(command.cwd)
        os.execve(command.argv[0], command.argv, command.env)


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda signum, frame: sys.exit(128 + signum))
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ImportError, ValueError, termios.error) as exc:
        sys.exit(f"bh: {exc}")
