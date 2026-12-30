"""G1 task orchestration for synchronous evaluation and live control."""
from __future__ import annotations

from bhddl.naming import is_non_object_body

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bhddl.activity import Conditions

from bhddl.mujoco.scene.scene import (assemble_scene, CompiledScene, make_portable_xml,
                              HIDDEN_Z_CUTOFF)
from bhddl.mujoco.scene.appearance import extract as extract_appearance
from bhddl.mujoco.scene.textures import inventory as texture_inventory
from bhddl.mujoco.scene.textures import stamp_texture_sets
from bhddl.mujoco.scene.objects import Binding, VariantSwitch
from bhddl.mujoco.backend import SamplingError
from bhddl.condition_evaluation import goal_step_labels
from bhddl.mujoco.task import TaskEvaluator, FailureMonitor, EvalConfig, FailureConfig, EvalResult

from .physics import PhysicsExecutor, DefaultRobotPose
from .seeding import BHDDLSeeder, DatasetSeeder, EpisodeSource, RngPair

@dataclass(frozen=True)
class StepInfo:
    result: EvalResult
    failed: bool
    reason: str



_PART_EPS = 1e-3      # m / quaternion component; see get_obj_states


class TaskEnv:
    """Orchestrator. Build with ``TaskEnv(activity, ...)`` (or ``TaskEnv.create``)."""

    def __init__(self, activity: str, *, seeder=None, seed: int = 0, problem: int = 0,
                 eval_config: EvalConfig = EvalConfig(),
                 failure_config: FailureConfig = FailureConfig(),
                 save_scene_xml: Path | None = None, auto_reset: bool = True):
        #: Which ``problem<N>.bhddl`` of the activity this env runs. 0 is the teleop default.
        self.problem = int(problem)
        self._conditions = Conditions(activity, self.problem, "mujoco")
        #: The problem's (lighting ...) atoms, stripped from :init before anything reads it;
        #: None when it has none (every problem0), which leaves the run as before.
        self.appearance = extract_appearance(self._conditions)
        #: Index of the episode the last reset() opened; keys the lighting draw.
        self._episode = -1
        assembled = assemble_scene(activity, self._conditions)   # reuse; don't re-parse the .bhddl
        self._scene = CompiledScene.compile(assembled)                 # THE compile
        self._variants = VariantSwitch(
            self._scene, assembled.variants, assembled.linked_slots, assembled.distinct_slots)
        self._rng = RngPair.from_seed(seed)
        #: The resolved run seed, kept readable: sim_1k_physics re-draws the texture-set
        #: assignment per episode from (this seed, episode index) at every reset.
        self.seed = int(seed)

        # bootstrap an active set so the evaluator's condition trees can bind; reset() reseeds.
        self._variants.activate(self._variants.choose_random(self._rng.py))
        boot_binding = Binding.build(self._scene, self._variants.active, self._conditions)

        self._evaluator = TaskEvaluator(self._scene, self._conditions, boot_binding, eval_config)
        # CutManager unparks bodies mid-episode, and a parked body has its collision
        # switched OFF -- pieces would fall through the cutting board and the vegetable
        # it replaced would grind against the floor plane it is now buried in. Only
        # VariantSwitch writes contype, so the mechanism borrows its sync through this
        # hook rather than becoming a second writer of the same field.
        self._evaluator.backend.parked_collision_sync = self._variants.sync_parked_collision
        self._executor = PhysicsExecutor(self._scene)
        self._failure = FailureMonitor(self._scene, failure_config)
        self._seeder = seeder if seeder is not None else BHDDLSeeder()
        self._binding = boot_binding
        self._dyn_cache = None            # cached stateful-object list; keyed on binding identity
        self._dyn_cache_binding = None
        self._flex_root_ids = frozenset()   # cloth roots among the dynamic bodies; see _dynamic_bodies
        # Last reported part poses, so the stream carries only what moved. None forces one
        # full report: the renderer measures motion from the first pose it is given.
        self._part_last = None
        #: [(link_name, body_id)] for the robot, built on first use (scene-scoped).
        self._robot_link_ids = None
        #: Labels for the `(seq ...)` children, built on first use (goal-scoped).
        self._goal_steps = None
        self._tick = 0

        # Use the same set indices for the initial scene and every reset.
        self.texture_counts = {
            cls: entry["sets"] for cls, entry in texture_inventory().items()}

        # Resolved text, so the scene travels as a message. The texture marker is stamped
        # AFTER the compile — the compiled physics never sees it, so the choice cannot
        # perturb placement.
        stamped_xml = stamp_texture_sets(assembled.xml, seed, self.texture_counts)
        self._scene_xml_text = make_portable_xml(stamped_xml, None)
        if save_scene_xml is not None:
            self._save_scene(save_scene_xml, assembled, stamped_xml)
        if auto_reset:
            self.reset()

    @classmethod
    def create(cls, activity: str, **kw) -> "TaskEnv":
        return cls(activity, **kw)

    #: Init predicates are sampled independently, so a layout can put one object inside
    #: another. Rather than teach every predicate about every other, seed and then ask
    #: MuJoCo whether the result is valid; on a bad layout, draw again.
    #:
    #: 1000, not the 200 this was. This budget also absorbs a SamplingError, and `nextto`
    #: leans on it by design: when all 12 of its direction draws hang the object over an
    #: edge, the clause cannot fix itself -- the SUPPORT was the wrong pick, and only a
    #: whole-layout redraw lets the outer `or` choose a different one. `wipe_table` is the
    #: tight case (the towel has to sit beside a dust patch that can land near a table's
    #: rim), and at 200 it simply failed to start.
    #:
    #: Measured over 40 seeds, wipe_table:
    #:
    #:     cap 200   failed 2/40   reset median 4.96 s  p90 6.37 s  max 6.84 s
    #:     cap 300   failed 1/40   reset median 5.07 s  p90 6.70 s  max 8.72 s
    #:     cap 500   failed 0/40   reset median 4.78 s  p90 6.10 s  max 8.49 s
    #:
    #: The median does not move because the loop breaks on the first good layout -- a cap
    #: is only ever paid by a seed that needs the retries. 500 already measured clean; the
    #: shipped 1000 is headroom above that, and its only cost is how long a layout that can
    #: NEVER be satisfied takes to say so: an attempt is ~34 ms, so a hopeless clause now
    #: spends ~34 s before raising instead of ~7 s. If a task ever starts hanging at reset
    #: for half a minute, that is this, and the clause is what needs fixing -- not the cap.
    #: BH_SEED_MAX_ATTEMPTS overrides.
    MAX_SEED_ATTEMPTS = int(os.environ.get("BH_SEED_MAX_ATTEMPTS", "1000"))

    #: How many times an unmet `inside` atom may force a full redraw. See the comment at
    #: the check itself: a redraw moves everything, so this cannot be unbounded.
    INSIDE_REJECT_LIMIT = int(os.environ.get("BH_INSIDE_REJECT_LIMIT", "8"))

    def _unmet_inside_atoms(self) -> str | None:
        """`(inside a b)` atoms from :init that are false with the layout as built.

        Returns a short description for the log, or None. Raw `_evaluate`, not `evaluate()`:
        the latter is gated by HOLD_TICKS and would report False for everything on the tick
        a layout is born.
        """
        ev = getattr(self, "_evaluator", None)
        atoms = getattr(ev, "_init_conditions", None) if ev is not None else None
        if not atoms:
            return None
        failed = []

        # ONLY the branch each `or` actually drew. Walking every branch raw-evaluates the
        # atoms of branches that were NOT chosen, against objects the chosen branch parked
        # 100 m away with `absent` -- always False. pour_trash writes each item's `inside`
        # atom in two of its three branches, so the naive walk reported up to 9 unmet atoms
        # (the same instance listed twice is the tell) on EVERY draw, burned all
        # INSIDE_REJECT_LIMIT redraws and printed "keeping the layout" every episode.
        #
        # `Disjunction.sampled_index` is the record of the draw, the same thing
        # `active_instances` descends. Duck-typed rather than imported: this module does not
        # otherwise depend on the condition classes. None means nothing was sampled (a
        # dataset-seeded episode), and the honest answer there is "unknown", so the whole
        # check is skipped rather than failing every layout.
        #
        # Filtering on `active_instances` is NOT enough and was tried: `(absent trash_3)`
        # MENTIONS trash_3, so an absent object is in that set too.
        absent, inside_atoms = set(), []

        def walk(node):
            if hasattr(node, "sampled_index"):
                idx = getattr(node, "sampled_index", None)
                if idx is None:
                    raise _NothingSampled
                walk((getattr(node, "children", None) or [])[idx])
                return
            predicate = getattr(node, "predicate", None)
            if predicate == "absent":
                absent.add(str(getattr(node, "input", None)))
            elif predicate == "inside":
                inside_atoms.append(node)
            for child in (getattr(node, "children", None) or ()):
                if isinstance(child, list):
                    for c in child:
                        walk(c)
                else:
                    walk(child)

        try:
            for a in (atoms if isinstance(atoms, (list, tuple)) else [atoms]):
                if a is not None:
                    walk(a)
        except _NothingSampled:
            return None

        for node in inside_atoms:
            i1, i2 = getattr(node, "input1", None), getattr(node, "input2", None)
            if str(i1) in absent or str(i2) in absent:
                continue
            scope = getattr(node, "scope", {}) or {}
            a, b = scope.get(i1), scope.get(i2)
            if not isinstance(a, int) or not isinstance(b, int):
                continue
            try:
                if not node._evaluate(a, b, getattr(node, "sub_predicate", None)):
                    failed.append(str(i1))
            except Exception:
                pass
        return f"{len(failed)} inside() atom(s) unmet ({', '.join(failed[:3])})" if failed else None

    # ---- episode lifecycle ----------------------------------------------------
    def reset(self) -> None:
        self._episode += 1
        self.layout_warnings = []
        # Applied forces outlive every step until something overwrites them, and not every
        # mechanism zeroes its own at reset: heat's turntable servo leaves its last torque,
        # which would act on the new episode's first substep.
        self._scene.data.qfrc_applied[:] = 0.0
        self._scene.data.xfrc_applied[:] = 0.0
        self._tick = 0
        self._failure.reset()
        self._evaluator.reset()
        # The live step set is a fact about THIS episode's layout (Sequence.live_children),
        # so the label cache cannot outlive a reset the way the goal structure does.
        self._goal_steps = None
        # Parts snap back to rest here. Clearing forces one full report, which is what the
        # renderer measures every later delta against.
        self._part_last = None
        attempts = max(1, self.MAX_SEED_ATTEMPTS) if getattr(self._seeder, "stochastic", False) else 1
        rejected = None
        inside_rejects = 0
        for attempt in range(1, attempts + 1):
            try:
                self._binding = self._seeder.seed(
                    self._scene, self._executor, self._variants, self._evaluator,
                    self._conditions, self._rng)
            except SamplingError as exc:
                rejected = str(exc)
                if attempt == attempts:
                    raise
                if attempt == 1:
                    print(f"[TaskEnv] reset: init constraint unmet ({rejected}), re-sampling",
                          flush=True)
                continue
            # VERIFY THE PLACEMENT, DO NOT TRUST IT. `inside` draws a spot and the solver
            # then gets a say: a piece seeded against a cavity wall, or overlapping a
            # sibling, is thrown clear and ends the episode on the table. Chasing every
            # path through the sampler found three separate causes and still left one
            # piece in forty outside the pot, so the postcondition is checked here instead
            # -- if an `inside` atom the task ASKED for is not true once the layout is
            # built, the layout is wrong and gets re-drawn like any other reject.
            #
            # Only `inside`. The other init predicates are either policies rather than
            # truths (`ontop (rear)` says where to START, and stays true if something is
            # nudged) or deliberately loose, and rejecting on those would spin.
            unmet = (None if os.environ.get('BH_SKIP_INSIDE_CHECK') == '1'
                     else self._unmet_inside_atoms())
            # CAPPED, and the cap is not caution. Rejecting on `inside` redraws the WHOLE
            # layout, which moves every other object too, and a task whose other
            # constraints are tight can be pushed somewhere they cannot be met at all:
            # `pour_trash_from_trash_bin_into_trash_cart` went from 3/3 to 1/3 this way,
            # failing on a `nextto` for the janitor cart that has nothing to do with
            # `inside`. A handful of redraws fixes the case this exists for -- a piece
            # thrown clear of the pot, which is rare -- and beyond that the layout we have
            # is better than one we cannot draw.
            if unmet and inside_rejects < self.INSIDE_REJECT_LIMIT:
                inside_rejects += 1
                rejected = unmet
                if inside_rejects == 1:
                    print(f"[TaskEnv] reset: {unmet}, re-sampling", flush=True)
                continue
            if unmet:
                self.layout_warnings.append(str(unmet))
                print(f"[TaskEnv] reset: {unmet} after {inside_rejects} redraws, "
                      f"keeping the layout", flush=True)
            bad = self._scene.find_penetrations()
            # A pair the sampler cannot move is not a reason to draw again. Two bodies
            # with no free joint between them sit where the scene put them at every
            # single draw, so redrawing is 1000 identical rejections and then keeping the
            # layout anyway -- about 20 s of reset, for nothing. The house is where this
            # showed up: its vendor art parks a garage door 81 mm inside the Openspace
            # wall and a room door 3 mm into it. Both are static, so they are also
            # harmless: nothing is ejected at t = 0, which is the thing this check is
            # actually for. The movable case is still rejected as before -- the three
            # dining stools, which were free bodies 115 mm inside the kitchen island and
            # DID get ejected, were fixed in the layout rather than tolerated here.
            # Negative ids are the scope's sentinels -- `floor.n.01_1` and friends name
            # no body -- so they are dropped rather than indexed.
            placed = {int(b)
                      for b in getattr(self._binding, "scope", {}).values()
                      if isinstance(b, (int, np.integer)) and 0 <= int(b) < self._scene.model.nbody}
            structural = [p for p in bad
                          if not self._scene.penetration_is_sampleable(p, placed)]
            bad = [p for p in bad if p not in structural]
            if structural and attempt == 1:
                print(f"[TaskEnv] reset: {len(structural)} overlap(s) no draw can fix, "
                      f"ignoring — {'; '.join(str(p) for p in structural[:3])}", flush=True)
            if not bad:
                break
            if attempt == attempts:
                self.layout_warnings.append(f"overlap after {attempts} attempts: {bad[0]}")
                print(f"[TaskEnv] reset: layout still has overlapping bodies after {attempts} "
                      f"attempts, keeping it — {'; '.join(str(p) for p in bad[:3])}", flush=True)
            elif attempt == 1:
                print(f"[TaskEnv] reset: discarding layout ({bad[0]}), re-sampling", flush=True)
        self.layout_attempts = attempt
        # The layout is final now, so which steps are real is decidable -- and must be
        # decided HERE, before anything reads goal_steps()/stage/progress. sim_1k_physics
        # prints the step list straight after reset(), long before the first eval tick.
        self._evaluator.mark_live_steps()
        if self.appearance is not None and self.appearance.has_lighting:
            look = self.appearance.lighting_look(self.seed, self._episode,
                                                 self._evaluator.lighting_tint)
            self._evaluator.set_lighting_look(look)
        else:
            look = self._evaluator.randomize_lighting(self._rng.np)
        if look:
            print(f"[TaskEnv] lighting: x{look['intensity_scale']:.2f}, "
                  f"{look.get('temperature_k', 'authored')} K, rgb {look['color']}", flush=True)

    def step(self, body_action, left_hand_action, right_hand_action, neck_action):
        self._executor.step(
            body_action,
            left_hand_action,
            right_hand_action,
            neck_action,
            after_substep=self._evaluator.advance_surface_states,
        )
        self._tick += 1
        result = self._evaluator.evaluate(self._tick)
        root_z = float(self._scene.data.qpos[2])
        failed, reason = self._failure.check(self._tick, root_z)
        return (result.success or failed), StepInfo(result, failed, reason)

    def goal_steps(self) -> list:
        """One label per sub-goal, from `bhddl.condition_evaluation.goal_step_labels`.

        What counts as a step, and why, is that function's to say — it walks the same tree
        `stage` is counted against. Only the LIVE steps are reported: a slot whose object was
        not spawned this episode is not a step (Sequence.live_children), so the count follows
        N and every step stays one atomic skill.

        Cached per EPISODE, not for the life of the env — which is what it used to be, back
        when the answer was a property of the goal structure alone. reset() clears the cache
        and marks the live set before returning, so this is well-defined from the moment
        reset() hands control back, and `get_success_metrics` can ask on every 50 Hz
        boundary without recomputing.
        """
        if self._goal_steps is None:
            self._goal_steps = goal_step_labels(self._evaluator.goal_conditions)
        return self._goal_steps

    @property
    def task(self):
        return self._conditions

    @property
    def evaluator(self):
        return self._evaluator

    def seed_layout(self, seed: int) -> None:
        """Select the layout RNG for the next trial without changing the run texture stream."""
        self._rng = RngPair.from_seed(seed)

    def close(self):
        pass

    # ---- consumer surface -----------------------------------------------------
    def get_pos(self) -> dict:
        return self._executor.get_state()

    def _dynamic_bodies(self):
        """Cached [(body_name, bid, dof_adr|None, parts, joints)] for everything that moves.

        Scope is EVERY top-level body that has a free joint or articulation joints, not just
        the task binding. The binding names the objects a task talks about; the renderer
        needs whatever can move. A supermarket has three fridges and the task binds one — the
        robot can still pull the other two open, and reporting only the bound one leaves them
        drawn shut for the rest of the episode.

        Rebuilt only when the binding changes, so the 50 Hz get_obj_states does no per-call
        name lookups (the set is fixed for a given scene).

        Included when the body has a free joint OR articulation joints — a fridge bolted to
        the floor still has doors that move, and reporting only free-jointed bodies leaves
        the renderer drawing it shut. `dof_adr` is None for those.

        The renderer uses world poses from `parts`. `joints` maps qpos
        addresses to the joint positions sent to the recorder.
        """
        if self._dyn_cache_binding is not self._binding:
            import mujoco
            model = self._scene.model
            # From the ASSEMBLED scene: CompiledScene has no `robot_bodies`, so the old
            # hasattr() was always False and this was always empty — the robot stayed out
            # only because is_non_object_body filters its one top-level body.
            robot = frozenset(getattr(self._scene.assembled, "robot_bodies", ()) or ())
            cache = []
            for bid in range(model.nbody):
                if model.body_parentid[bid] != 0:          # top-level bodies only
                    continue
                body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
                # `world` is MuJoCo's root, not an object: every static geom hangs off it,
                # so taking it would sweep the whole scene into one entry.
                if (not body_name or body_name == "world"
                        or is_non_object_body(body_name) or body_name in robot):
                    continue
                try:
                    _, dadr = self._scene.free_joint_adr(body_name)   # DYNAMIC objects only
                except KeyError:
                    dadr = None                    # fixed body; keep it if it articulates
                joints = self._scene.articulation_joint_adrs(body_name)
                parts = self._child_bodies(bid)
                # A cloth root has neither: no free joint, and its vertices' slides are
                # unnamed. It still moves -- its root frame at placement, its vertices
                # every step -- so it rides along as a root pose plus `parts`.
                if dadr is not None or joints or body_name in self._scene.flex_roots():
                    cache.append((body_name, bid, dadr, parts, joints))
            self._dyn_cache = cache
            self._flex_root_ids = frozenset(self._scene.flex_roots().values())
            self._dyn_cache_binding = self._binding
        return self._dyn_cache

    def _child_bodies(self, root_bid: int):
        """[(name, body_id)] for every descendant of root_bid, excluding itself."""
        import mujoco
        model = self._scene.model
        out, frontier = [], {root_bid}
        for bid in range(root_bid + 1, model.nbody):       # children always follow parents
            if model.body_parentid[bid] in frontier:
                frontier.add(bid)
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
                if name:
                    out.append((name, bid))
        return out

    def resend_parts(self) -> None:
        """Make the next get_obj_states() report every part, not just the moved ones.

        The parts stream is a delta: a part is sent when it moves, and omission means
        "unchanged". That only works for a listener present from the first frame. The
        renderer is not — Kit boots for 25-40 s while physics is already running — so it
        misses the one report a part that never moves will ever produce.

        A fridge door self-heals: the task opens it, it moves, it gets sent. Dust does
        not. Its patches are scattered once and then never move again, and it has no
        geometry outside them, so a missed first report makes the whole object invisible
        for the rest of the episode. Call this whenever a listener announces itself.
        """
        self._part_last = None

    def _part_tracker(self, bodies):
        """Per-part motion baseline for `bodies`, as arrays: (bodies, bids, spans, pos, quat, seen).

        The delta check below used to run two numpy reductions per part per call. That is
        975 of them per cycle in an office (489 parts), and at 50 Hz it was the single
        biggest line in get_obj_states -- 1.6 of its 1.9 ms, for a comparison that is
        elementwise and therefore one array op. `spans[i]` is the half-open range of part
        rows belonging to `bodies[i]`, so the per-body loop still walks parts in the order
        the cache lists them and the emitted dicts keep their key order.

        Rebuilt when `_dynamic_bodies()` hands back a different cache (the binding changed)
        or when `_part_last` has been cleared -- which is exactly the `resend_parts()` /
        post-reset contract: `seen` starts all-False, so the next call reports every part.
        """
        st = self._part_last
        if st is not None and st[0] is bodies:
            return st
        bids = []
        spans = []
        flex_spans = []
        for _name, _bid, _dadr, parts, _joints in bodies:
            start = len(bids)
            bids.extend(pbid for _pname, pbid in parts)
            spans.append((start, len(bids)))
            # Cached here, not rediscovered per call: the all-or-nothing rule in
            # get_obj_states would otherwise walk every body (489 parts in an office) at
            # 50 Hz to find the two or three that are cloth.
            if _bid in self._flex_root_ids and len(bids) > start:
                flex_spans.append((start, len(bids)))
        n = len(bids)
        st = (bodies, np.asarray(bids, dtype=np.int32), spans,
              np.zeros((n, 3)), np.zeros((n, 4)), np.zeros(n, dtype=bool),
              tuple(flex_spans))
        self._part_last = st
        return st

    def get_obj_states(self) -> dict:
        d = self._scene.data
        out = {}
        bodies = self._dynamic_bodies()
        _b, part_bids, spans, pos_last, quat_last, seen, flex_spans = self._part_tracker(bodies)
        if part_bids.size:
            # One gather + two reductions for the whole scene, in place of two per part.
            # Same elementwise subtraction, abs and max against the same stored float64s
            # the per-part version compared, so a part is reported on exactly the frames it
            # was reported on before. Rows with seen=False compare against zeros, which is
            # harmless: `~seen` has already marked them moved.
            part_pos = d.xpos[part_bids]
            part_quat = d.xquat[part_bids]
            moved = ~seen
            np.logical_or(moved, np.abs(part_pos - pos_last).max(axis=1) > _PART_EPS,
                          out=moved)
            np.logical_or(moved, np.abs(part_quat - quat_last).max(axis=1) > _PART_EPS,
                          out=moved)
            # A FLEX's drivers are a coupled set, not independent parts: the renderer
            # skins the mesh by BLENDING them, so sending only the subset that crossed
            # the threshold draws a shape assembled from drivers at different instants --
            # part of the rim following the physics and part of it lagging, which reads
            # as one corner gone out of round rather than as a uniform delay. All or
            # nothing for them. Measured on a scripted spatula flip: through the 0.8 s
            # flip the patty sent 9.5 of its 19 drivers per frame while 14.0 had moved.
            # The threshold stays right for a door or a drawer, where one part lagging
            # costs the others nothing.
            for lo, hi in flex_spans:
                if moved[lo:hi].any():
                    moved[lo:hi] = True
        for i, (body_name, bid, dadr, parts, joints) in enumerate(bodies):
            entry = {}
            # A parked variant is not a scene object: VariantSwitch hides the unselected
            # ones 100 m underground, and reporting them makes the renderer keep every
            # variant visible and ray-traced down there for the whole episode.
            is_cloth = bid in self._flex_root_ids
            if (dadr is not None or is_cloth) and d.xpos[bid][2] < HIDDEN_Z_CUTOFF:
                continue
            if dadr is not None:
                entry.update({
                    "position": d.xpos[bid].tolist(), "quaternion": d.xquat[bid].tolist(),
                    "linear_velocity": d.qvel[dadr:dadr + 3].tolist(),
                    "angular_velocity": d.qvel[dadr + 3:dadr + 6].tolist(),
                })
            elif is_cloth:
                entry.update({
                    "position": d.xpos[bid].tolist(), "quaternion": d.xquat[bid].tolist(),
                    "linear_velocity": [0.0, 0.0, 0.0], "angular_velocity": [0.0, 0.0, 0.0],
                })
            if parts:
                # World poses, not joint angles: the renderer needs no kinematics of its
                # own and no agreement on joint names — it just places prims. Only the ones
                # that MOVED: omitting a part already means "unchanged" downstream, and a
                # supermarket has ~23 panels of which the operator opens one.
                #
                # The baseline is committed HERE and not next to the mask, because a body
                # parked below HIDDEN_Z_CUTOFF leaves via `continue` above: its parts must
                # keep the baseline they had, so that unhiding it reports them again.
                start, stop = spans[i]
                idx = start + np.flatnonzero(moved[start:stop])
                if idx.size:
                    poses = part_pos[idx].tolist()
                    quats = part_quat[idx].tolist()
                    entry["parts"] = {
                        parts[j - start][0]: {"position": poses[k], "quaternion": quats[k]}
                        for k, j in enumerate(idx)
                    }
                    pos_last[idx] = part_pos[idx]
                    quat_last[idx] = part_quat[idx]
                    seen[idx] = True
            if joints:
                entry["joint_positions"] = {
                    name: (float(d.qpos[qadr]) if qwidth == 1
                           else d.qpos[qadr:qadr + qwidth].tolist())
                    for name, qadr, qwidth, _dadr, _dwidth in joints
                }
            out[body_name] = entry
        return out

    def loaded_objects(self) -> dict[str, np.ndarray]:
        """{body name: world position} of every object in the scene now, read-only.

        The same bodies, by the same rule, that get_obj_states() reports (a parked variant
        is not in the scene), and the names a recorded episode lists as `object_names`. It
        leaves get_obj_states' moved-part tracking alone, so anyone other than the renderer
        can ask, at any time: a rollout reads after reset which variant of each task object
        was loaded and where it stands.
        """
        d = self._scene.data
        out = {}
        for body_name, bid, dadr, _parts, _joints in self._dynamic_bodies():
            # get_obj_states' parked-variant rule; _dynamic_bodies() fills _flex_root_ids.
            if (dadr is not None or bid in self._flex_root_ids) and d.xpos[bid][2] < HIDDEN_Z_CUTOFF:
                continue
            out[body_name] = d.xpos[bid].copy()
        return out

    def get_rest_poses(self) -> dict:
        """{body_name: {position, quaternion}} for every body at qpos0, in WORLD.

        The renderer draws an articulated part as "what the vendor authored, plus how far
        it has moved since rest", so it needs to know which physics pose corresponds to the
        authored geometry. It used to assume that was the first pose it was sent — but the
        first message goes out AFTER the task's initial conditions are applied, so a task
        that seeds a fridge door open makes the renderer treat "open" as rest and draw the
        vendor's closed door for the whole episode, every episode.

        qpos0 is the configuration the vendor's asset was authored in, so this is the
        pairing the renderer actually needs. Computed on a scratch MjData: the live sim is
        mid-episode and must not be perturbed to answer a question about rest.
        """
        import mujoco
        model = self._scene.model
        d0 = mujoco.MjData(model)
        d0.qpos[:] = model.qpos0[:]
        body_pos = model.body_pos.copy()
        model.body_pos[:] = self._scene.body_pos0
        try:
            mujoco.mj_forward(model, d0)
        finally:
            model.body_pos[:] = body_pos
        out = {}
        for bid in range(model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if name:
                out[name] = {"position": d0.xpos[bid].tolist(),
                             "quaternion": d0.xquat[bid].tolist()}
        return out

    def get_robot_link_poses(self) -> dict:
        """{link_name: {position, quaternion}} for every body of the robot, in WORLD.

        Same principle as `parts` above, applied to the robot: world poses, not joint
        angles. A renderer that is only drawing has no business running forward kinematics
        — and the Isaac backend was doing exactly that, feeding joint angles to PhysX
        purely so PhysX would hand back the link transforms MuJoCo had already computed.
        That cost an articulation, a physics scene and an ArticulationRootAPI on the robot
        asset, in a node that never steps physics.

        No change detection here, unlike `parts`. The robot is what moves; filtering would
        spend a comparison per link per frame to discover that they all moved.
        """
        import mujoco
        model, d = self._scene.model, self._scene.data
        if self._robot_link_ids is None:
            # From the ASSEMBLED scene, not the compiled one — only assembly recorded which
            # bodies came from the robot xml. Off the compiled scene it silently yields an
            # empty set, and from there a renderer waiting forever for links.
            robot = frozenset(getattr(self._scene.assembled, "robot_bodies", ()) or ())
            self._robot_link_ids = [
                (n, bid) for bid in range(model.nbody)
                if (n := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)) in robot]
            if not self._robot_link_ids:
                raise RuntimeError(
                    "no robot links in the assembled scene — the renderer draws the robot "
                    "from these poses, so an empty set is a silent blank robot, not a "
                    "degraded one")
            print(f"[env] robot links reported to the renderer: "
                  f"{len(self._robot_link_ids)}", flush=True)
        return {n: {"position": d.xpos[bid].tolist(),
                    "quaternion": d.xquat[bid].tolist()}
                for n, bid in self._robot_link_ids}

    @property
    def model(self):
        return self._scene.model

    @property
    def data(self):
        return self._scene.data

    @property
    def scene(self) -> CompiledScene:
        return self._scene

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def scene_xml_text(self) -> str:
        """Assembled scene XML with absolute asset paths."""
        return self._scene_xml_text

    # ---- artifact -------------------------------------------------------------
    def _save_scene(self, path: Path, assembled, xml: str | None = None) -> None:
        import json
        path = Path(path)
        out_dir = path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        # xml is the texture-stamped variant of assembled.xml when given, so a saved
        # scene reproduces the run's look, not just its layout.
        path.write_text(make_portable_xml(xml if xml is not None else assembled.xml, out_dir))
        manifest = {
            "activity": assembled.activity,
            "problem": self.problem,
            "active_variants": dict(self._variants.active),
            "task_objects": sorted(assembled.task_objects),
        }
        path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))


# Backward-compat shim

def _resolve_bhddl_seed(seed: int | None) -> int:
    """Decide the RNG seed for a BHDDLEnv, controllable via the BH_BHDDL_SEED env var.

      * BH_BHDDL_SEED=<int>  -> pin the seed (reproducible layout every launch)
      * BH_BHDDL_SEED unset  -> a fresh random seed each launch (the pre-determinism-fix
                               behaviour), PRINTED so a run can be reproduced later
      * explicit seed=<int> passed by the caller (e.g. tests) always wins over the "unset"
        random path, but BH_BHDDL_SEED still overrides it.

    Sampling is now deterministic from the seed, so without this a fixed default made every
    teleop launch identical."""
    import secrets
    env_seed = os.environ.get("BH_BHDDL_SEED", "").strip()
    if env_seed:
        chosen = int(env_seed)
        print(f"[BHDDLEnv] BHDDL seed pinned to {chosen} (BH_BHDDL_SEED)", flush=True)
        return chosen
    if seed is not None:
        return seed
    chosen = secrets.randbelow(2**31)
    print(f"[BHDDLEnv] BHDDL seed randomized to {chosen} "
          f"(set BH_BHDDL_SEED={chosen} to reproduce this layout)", flush=True)
    return chosen


class _NothingSampled(Exception):
    """No `or` in :init has been drawn yet, so there is no branch to check."""


class BHDDLEnv(TaskEnv):
    """Maps the old BHDDLEnv(init_mode, bhddl_activity, ...) contract onto TaskEnv.

      * settable ``dataset_init_path`` / ``dataset_frame_idx``.
      * ``step()`` returns ``(terminated, info_dict)`` with success/stage/progress/
        goal_success_raw;
      * ``complete_cycle()`` advances the goal-hold/failure clock once per control cycle,
        from either ``step()`` or the 1 kHz node's cycle boundary.
      * ``sim_dt``, ``default_body_pos``, ``substep``, ``last_*_hand_action``,
        ``get_success_metrics``, ``is_episode_complete``.
    """

    def __init__(self, init_mode="bhddl", bhddl_activity=None, dataset_init_path=None,
                 dataset_frame_idx=0, dataset_augmentation=False,
                 freeze_objects_from_dataset=False, failure_checker_config=None,
                 seed: int | None = None, bhddl_problem: int = 0,
                 **kwargs):
        self.init_mode = init_mode
        self.bhddl_activity = bhddl_activity
        self.dataset_init_path = dataset_init_path
        self.dataset_frame_idx = dataset_frame_idx
        self.dataset_augmentation = dataset_augmentation
        # NOTE: the old freeze_objects_from_dataset mode (clean BHDDL robot pose + objects
        # pinned to the dataset frame) is mapped to plain dataset seeding for now — the
        # robot ALSO comes from the dataset frame. Not fully replicated.
        self.freeze_objects_from_dataset = freeze_objects_from_dataset

        if init_mode == "dataset" and dataset_init_path is None:
            raise ValueError("init_mode='dataset' requires dataset_init_path")

        self.step_count = 0
        self.episode_start_step = 0
        self.last_left_hand_action = np.zeros(7)
        self.last_right_hand_action = np.zeros(7)
        self._last_result: EvalResult | None = None
        self._last_failed = False
        self._last_reason = ""
        self._seeder_key: tuple | None = None
        self._default_pose = DefaultRobotPose()

        # Goal-hold length: default from EvalConfig, BH_GOAL_HOLD_TICKS overrides.
        _hold = os.environ.get("BH_GOAL_HOLD_TICKS")
        _eval_cfg = EvalConfig(goal_hold_ticks=int(_hold)) if _hold else EvalConfig()
        # auto_reset=False: sim_1k calls env.reset()
        # right after construction, so seeding here too would double-seed — placing objects once,
        # then visibly re-sampling them on the node's reset. Leave the single seed to reset().
        super().__init__(bhddl_activity, seed=_resolve_bhddl_seed(seed),
                         problem=bhddl_problem, eval_config=_eval_cfg,
                         failure_config=FailureConfig.from_mapping(failure_checker_config),
                         save_scene_xml=kwargs.get("save_scene_xml"),
                         auto_reset=False)

    # ---- episode lifecycle ------------------------------------------------
    def _uses_dataset(self) -> bool:
        return (self.init_mode == "dataset"
                or (self.freeze_objects_from_dataset and self.dataset_init_path is not None))

    def reset(self) -> None:
        if self._uses_dataset() and self.dataset_init_path is not None:
            key = (str(self.dataset_init_path), int(self.dataset_frame_idx),
                   bool(self.dataset_augmentation))
            if key != self._seeder_key:
                self._seeder = DatasetSeeder(EpisodeSource(self.dataset_init_path),
                                             frame_idx=self.dataset_frame_idx,
                                             augment=self.dataset_augmentation)
                self._seeder_key = key
        super().reset()
        self.episode_start_step = self.step_count
        self._last_result = None
        self._last_failed = False
        self._last_reason = ""
        st = self.get_pos()
        self._record_hands(st["left_hand_pos"], st["right_hand_pos"])

    def _record_hands(self, left, right, dtype=None) -> None:
        self.last_left_hand_action = np.array(left, dtype=dtype, copy=True)
        self.last_right_hand_action = np.array(right, dtype=dtype, copy=True)

    def step(self, body_action, left_hand_action, right_hand_action, neck_action):
        self._record_hands(left_hand_action, right_hand_action, np.float64)
        self._executor.step(
            body_action,
            left_hand_action,
            right_hand_action,
            neck_action,
            after_substep=self._evaluator.advance_surface_states,
        )
        return self.complete_cycle()

    def complete_cycle(self, *, applied_hands=None) -> tuple[bool, dict]:
        if applied_hands is not None:
            self._record_hands(*applied_hands, dtype=np.float32)
        self.step_count += 1
        if applied_hands is None:
            self._tick = self.step_count
        info = self.get_success_metrics()
        return self.is_episode_complete(), info

    def substep(self, body_target, left_hand_target, right_hand_target, neck_target) -> None:
        """One 1 kHz physics tick (the split-pipeline node drives this directly)."""
        self._executor.substep(body_target, left_hand_target, right_hand_target, neck_target)
        self._evaluator.advance_surface_states()

    def get_success_metrics(self) -> dict:
        """Evaluate goal + failure at the current step_count; caches for
        is_episode_complete() (must be called first, as before)."""
        r = self._evaluator.evaluate(self.step_count)
        failed, reason = self._failure.check(
            self.step_count - self.episode_start_step, float(self._scene.data.qpos[2]))
        self._last_result, self._last_failed, self._last_reason = r, failed, reason
        out = {"success": r.success, "stage": r.stage,
               "progress": r.progress, "goal_success_raw": r.goal_raw,
               "failure_reason": reason,
               "n_steps": len(self.goal_steps())}
        lights = self._evaluator.lights()
        if lights:
            out["lights"] = lights
        appearance = self._evaluator.appearance()
        if appearance:
            out["appearance"] = appearance
        burners = self._evaluator.burners()
        if burners:
            out["burners"] = burners
        return out

    def is_episode_complete(self) -> bool:
        if self._last_result is None:
            return False
        return bool(self._last_result.success or self._last_failed)

    # ---- physics passthroughs ----------------------------------------------
    @property
    def sim_dt(self) -> float:
        return self._executor.sim_dt

    @property
    def default_body_pos(self) -> np.ndarray:
        return self._default_pose.body_pos
