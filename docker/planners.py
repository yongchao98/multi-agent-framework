"""Hand-written planners for the four environments. No language model is involved.

Each function reads the state from the text of an upstream prompt and returns the next plan in the
format that the prompt asks for. The same planner answers in every framework, so all of them get the same plans.
"""
import ast
import itertools
import re
from collections import deque

CELL = re.compile(r"Agent\[([\d.]+), ([\d.]+)\]: (I am )?in square\[[\d.]+, [\d.]+\], "
                  r"(?:I )?can observe (\[.*?\]), (?:I )?can do (\[.*\])")


def cells(prompt):
    """Return [((row, column), is_own_line, observed items, possible actions)] of a BoxNet prompt."""
    return sorted(((float(r), float(c)), not other, ast.literal_eval(items), ast.literal_eval(actions))
                  for r, c, other, items, actions in CELL.findall(prompt))


def agent(cell):
    return f"Agent[{cell[0]}, {cell[1]}]"


# ---------------------------------------------------------------- BoxNet1: boxes in cells, no collisions
def boxnet1(prompt):
    plan, wishes = {}, {}
    grid = {cell: items for cell, _, items, _ in cells(prompt)}
    for color in sorted({item.split("_")[1] for items in grid.values() for item in items}):
        boxes = [cell for cell in sorted(grid) for item in grid[cell] if item == f"box_{color}"]
        targets = [cell for cell in sorted(grid) for item in grid[cell] if item == f"target_{color}"]
        pairs = min(itertools.permutations(targets), key=lambda order: sum(map(distance, boxes, order)))
        for box, target in zip(boxes, pairs):
            wishes.setdefault(box, []).append((-distance(box, target), color, target))
    for (row, column), candidates in wishes.items():
        _, color, target = min(candidates)
        if target == (row, column):
            plan[agent((row, column))] = f"move(box_{color}, target_{color})"
            continue
        if target[0] != row:
            row_to, column_to = row + (1 if target[0] > row else -1), column
        else:
            row_to, column_to = row, column + (1 if target[1] > column else -1)
        plan[agent((row, column))] = f"move(box_{color}, square[{row_to}, {column_to}])"
    return plan


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ---------------------------------------------------------------- BoxNet2: one box per corner, collisions
def corners(cell):
    return [(cell[0] + dr, cell[1] + dc) for dr in (-0.5, 0.5) for dc in (-0.5, 0.5)]


def boxnet2_state(prompt):
    """Boxes and targets. The upstream prompt of a local agent shows the targets of another cell as its own,
    so the own line is only used for boxes and a target that nobody else sees is in the own cell."""
    boxes, targets, own_cell = {}, {}, None
    for cell, own, items, actions in cells(prompt):
        moves = {}
        for name, x, y in re.findall(r"move\(box_(\w+), position\(([\d.]+), ([\d.]+)\)\)", " ".join(actions)):
            moves.setdefault(name, set()).add((float(x), float(y)))
        for name, destinations in moves.items():
            boxes[name] = (set(corners(cell)) - destinations).pop()
        if own:
            own_cell = cell
        else:
            targets.update({item.split("_")[1]: cell for item in items})
    for name in boxes:
        targets.setdefault(name, own_cell)
    return boxes, targets, [cell for cell, *_ in cells(prompt)]


def boxnet2(prompt):
    boxes, targets, grid = boxnet2_state(prompt)
    plan, reserved, busy = {}, set(boxes.values()), set()
    order = sorted(boxes, key=lambda name: (len(route(boxes[name], targets[name], grid, set())), name))
    for name in order:
        path = route(boxes[name], targets[name], grid, reserved - {boxes[name]})
        if not path:
            continue
        if len(path) == 1:
            if targets[name] not in busy:
                busy.add(targets[name])
                plan[agent(targets[name])] = f"move(box_{name}, target_{name})"
            continue
        free = [cell for cell in grid if boxes[name] in corners(cell) and path[1] in corners(cell) and cell not in busy]
        if free:
            busy.add(free[0])
            reserved.add(path[1])
            plan[agent(free[0])] = f"move(box_{name}, position({path[1][0]}, {path[1][1]}))"
    return plan


def route(start, target, grid, blocked):
    """Shortest list of corners from start to any corner of the target cell."""
    previous, queue = {start: None}, deque([start])
    while queue:
        corner = queue.popleft()
        if corner in corners(target):
            path = []
            while corner:
                path.append(corner)
                corner = previous[corner]
            return path[::-1]
        for cell in grid:
            if corner in corners(cell):
                for following in corners(cell):
                    if following not in previous and following not in blocked:
                        previous[following] = corner
                        queue.append(following)
    return []


def boxnet2_collision(prompt):
    """A plan that moves one box onto the corner of another box, or None when no two boxes share a cell."""
    boxes, _, grid = boxnet2_state(prompt)
    for cell in grid:
        inside = sorted(name for name in boxes if boxes[name] in corners(cell))
        if len(inside) > 1:
            x, y = boxes[inside[1]]
            return {agent(cell): f"move(box_{inside[0]}, position({x}, {y}))"}
    return None


def boxnet2_collides(prompt, plan):
    boxes = boxnet2_state(prompt)[0]
    for name, x, y in re.findall(r"move\(box_(\w+), position\(([\d.]+), ([\d.]+)\)", " ".join(plan.values())):
        boxes[name] = (float(x), float(y))
    return len(set(boxes.values())) < len(boxes)


# ---------------------------------------------------------------- BoxLift: weights unknown, volumes known
def boxlift(prompt):
    boxes = numbers("box", "V", prompt.rsplit("The left boxes in the warehouse are:", 1)[1].split("\n", 1)[0])
    lifters = numbers("agent", "W", prompt.rsplit("agents in the warehouse are:", 1)[1].split("\n", 1)[0])
    failed = {}
    for volume, group in re.findall(r"weight of box\[([\d.]+)V\] is higher than the summation of lifting "
                                    r"capability of (.*?), so", prompt):
        failed[float(volume)] = max(failed.get(float(volume), 0), sum(numbers("agent", "W", group)))
    needs = {box: max(box * 1.05, failed.get(box, 0) * 1.05 + 0.5 if box in failed else 0) for box in boxes}
    plan, free = {}, sorted(lifters)
    for box in sorted(needs, key=lambda b: (-needs[b], b)):
        if needs[box] >= sum(lifters) and not plan:
            group = list(lifters)
        else:
            groups = [g for size in range(1, len(free) + 1) for g in itertools.combinations(free, size)
                      if sum(g) >= needs[box]]
            if not groups:
                continue
            group = min(groups, key=lambda g: (sum(g), len(g), g))
        for lifter in group:
            free.remove(lifter)
        plan[f"box[{box}V]"] = ", ".join(f"agent[{lifter}W]" for lifter in group)
    return plan


def numbers(name, unit, text):
    return [float(value) for value in re.findall(rf"{name}\[([\d.]+){unit}\]", text)]


# ---------------------------------------------------------------- Warehouse: robots on tracks, collisions
def warehouse_state(prompt):
    boxes = [(float(r), int(float(c))) for r, c in re.findall(
        r"box_([\d.]+)_([\d.]+), ", prompt.rsplit("in the warehouse are: ", 1)[1].split("\n", 1)[0])]
    robots = {}
    for name, where in re.findall(r"I am (agent\d+), I am in (.*)", prompt):
        place = re.match(r"track_(\d+) and column_(\d+), I am (not )?having", where)
        robots[name] = (int(place[1]), int(place[2]), place[3] is None) if place else None
    tracks, columns = map(int, re.search(r"in total (\d+) tracks and (\d+) columns", prompt).groups())
    return boxes, robots, tracks, columns


def warehouse_options(robot, boxes, tracks, columns):
    """Return [(action, next robot state, picked box)]. The upstream checker rejects "move to track_0"."""
    if robot is None:
        return [(None, None, None)] + [(f"move to track_{t}", (t, 0, False), None) for t in range(1, tracks)]
    track, column, loaded = robot
    options = [(None, robot, None)]
    if column > 0:
        options.append(("move left", (track, column - 1, loaded), None))
    else:
        options.append(("move to target", None, None))
    if column < columns - 1:
        options.append(("move right", (track, column + 1, loaded), None))
    if not loaded:
        options += [(f"pick box_{box[0]}_{float(box[1])}", (track, column, True), box)
                    for box in boxes if box[1] == column and abs(box[0] - track) == 0.5]
    return options


def warehouse_steps(robot, box, tracks):
    """Steps until an unloaded robot has picked the box."""
    entry = max(1, int(box[0] - 0.5))
    if robot is None:
        return 2 + box[1] if entry < tracks else 99
    if abs(robot[0] - box[0]) == 0.5:
        return abs(robot[1] - box[1]) + 1
    return robot[1] + 1 + 2 + box[1]


def warehouse(prompt):
    boxes, robots, tracks, columns = warehouse_state(prompt)
    names = sorted(robots)
    goals, left = {}, list(boxes)
    empty = [name for name in names if robots[name] is None or not robots[name][2]]
    while empty and left:
        _, name, box = min((warehouse_steps(robots[n], b, tracks), n, b) for n in empty for b in left)
        goals[name] = box
        empty.remove(name)
        left.remove(box)
    best = None
    for combination in itertools.product(*(warehouse_options(robots[n], boxes, tracks, columns) for n in names)):
        places = [state[:2] for _, state, _ in combination if state]
        picked = [box for _, _, box in combination if box]
        if len(set(places)) < len(places) or len(set(picked)) < len(picked):
            continue
        cost = 0
        for name, (_, state, box) in zip(names, combination):
            if state and state[2]:
                cost += state[1] + 1
            elif box is None and name in goals:
                cost += warehouse_steps(state, goals[name], tracks) + 20
            elif state:
                cost += 0.1 * (state[1] + 1)
        if best is None or cost < best[0]:
            best = (cost, combination)
    return {name: action for name, (action, _, _) in zip(names, best[1]) if action}


def warehouse_collision(prompt):
    """A plan that brings two robots to the same place while the others wait, or None if that is impossible."""
    _, robots, tracks, columns = warehouse_state(prompt)
    options = {name: warehouse_options(robots[name], [], tracks, columns) for name in robots}
    for one, two in itertools.combinations(sorted(robots), 2):
        for (action1, state1, _), (action2, state2, _) in itertools.product(options[one], options[two]):
            if state1 and state2 and state1[:2] == state2[:2]:
                return {name: action for name, action in ((one, action1), (two, action2)) if action}
    return None


def warehouse_collides(prompt, plan):
    robots = warehouse_state(prompt)[1]
    places = []
    for name, robot in robots.items():
        action = plan.get(name, "")
        if robot is None:
            if "track" in action:
                places.append((int(action.rsplit("_", 1)[1]), 0))
        elif action != "move to target":
            places.append((robot[0], robot[1] + ("right" in action) - ("left" in action)))
    return len(set(places)) < len(places)
