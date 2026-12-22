"""Advancing game time as a request (owner, 2026-11-30 and 2026-12-01; LEARNING.md 1): four kinds, and the
list of changes the last stops for.

  advance_frame   one frame: one update of the game. (A player's two presses of pause, close together, pass
                  none, one or two. What is sent is no press: below.)
  advance_short   STEP frames (0.25 s of game time).
  advance_medium  MEDIUM frames (2 s). No listed change stops it.
  advance_event   steps of STEP frames until the end of the first one in which a listed change
                  happened (LIST), EVENT frames (30 s) when there is none.

Four types with no field, not one with a kind: the frame holds a request to its fields' types, so a
kind that is none of the four would be a text like any other, and an environment's own rule would
have to refuse it; four types have nothing that could be wrong, and are the four candidates.

All four also stop where the game stops (game_stop): an event's dialog, the run over, a window that
takes the input, an arrival (the ship no longer jumping; a WAIT over). The answer:
  {"frames": how many passed, "stopped": "cap", "listed" or the game's own ("event", "gameover",
  "arrival", "window:NAME"), "changes": the names of the listed changes of the last step
  (advance_event; in the order of LIST; also where the game stopped in the same step)}
`frames` is more than the cap only where an arrival was pending at its end (main.lua, a step's stop
rule): those frames are the game's own. (An advance_frame then answers more than one.)

What is sent: no key and no mouse. Each step of any advance, the present loop's too, is the bridge's op "step"
(lua/main.lua): it writes CommandGui::bPaused false, lets the game's loops run and writes it true after the
last. Pressing space is what a player does to get the same frames, not what is sent; that they are the same
was measured (scripts/probes/framekey.py): in fights, k frames asked for one by one and k loops between two
presses of the game's own pause key leave the same whole state, generator and loop counter, the two pause
flags included. They leave another value in the tutorial's copy of the flag (0xa3a830, which its CheckState
alone reads; a running tutorial is an impossible state) and in the bridge's own count of game time, which
counts the loops of a step alone.

What a frame is: one loop of the game's run with the bridge's own pause (CommandGui::bPaused) released,
which is what the present loop counts and what the bridge's clock (`time`) adds up. The game may hold a
pause of its own in it, one no player sets or releases (CommandGui::IsPaused 0x4fa4f0 ORs the flag at
0x3292 in; CApp::OnLoop 0x41bed7 then runs PauseLoop for the world, and no ship is updated), or may take the
player's away. The pause key does nothing in these three cases (framekey.py, states):
  a WAIT                          the star map stands open, and the wait's timer runs: with the flag set too
  a flight                        the game clears the pause flag on every flight loop (CommandGui::OnLoop
                                  0x4fea2a), and the pause key returns immediately (SpaceBar 0x4f84f2).
                                  Only the bridge sets the flag at a step's end. From the ordinary flight state
                                  (lead 1), the request, key and no input agreed on ship updates and the collected
                                  game state in 16/16 comparisons. Starting at the bridge's hold (lead 0), the
                                  key and no input lost their first ship update to that flag. The request released
                                  it and passed one more ship update in 16/16 comparisons.
  a dialog that is still opening  its window is up and no choice is laid out yet: with the flag set too
The wait's timer, the flight and the dialog go on in those frames: that is game time as a player sees it
and it counts, here and in whatever is counted on this clock. A frame is a sixtieth of a second only where
the clock is fixed (env.FAST, env.WATCH): under the game's own clock a step is measured by its time and
its frames have no one length, so a Passing asked there is misdeclared (frame.Request.passage).

What decides a stop, and so when the next decision comes, is the masked observation at the ends of the
steps (the boundaries) and nothing else: a named value changed in a named direction between two
boundaries. Never the raw state, never the fight record. What happens and is undone between two
boundaries is not seen: an enemy's beam fired and gone, a weapon's full charge where it is let go
in the same step (that it is gone is seen), a projectile gone where another of its kind appears.

A boundary is a frame count. What is compared of the states there, whichever requests brought the game to them
(scripts/advancecheck.py play; a frame, a short advance and a whole advance at a time): at the end of a request
of the bot's, the whole raw states and the fight records; at the boundaries on the way, what the mask gives.
Where the boundaries of a request lie is its own: STEP frames apart, counted from the frame it was
asked at, the last of them cut to the cap; an advance_frame has one, a frame on. After one the next
request's boundaries are off the grid the requests before had, and so is what it compares; no entry knows
of a grid. The one value an entry needs of the boundaries before the last (which of our crew were losing
health) is kept from one request to the next (frame.Request.passage), while the crew it was told of is the
same (still_falling). It is what the last two steps showed, as long as those steps were: after two
advance_frame, two frames. A member shown to lose health in either goes on losing it; one whose health fell
before them and not in them is no longer losing it, and the next fall is told again, as after any two steps
without. Two steps and not one, because health is given as it is shown (HEALTH): the slowest steady loss the
game deals (0.53 a step of a quarter second: 138 steps of the golden runs as they were recorded with the game's
own numbers) takes a whole number off the tooltip in every second step at least, so a loss that goes on shows a
step without one between two with, and no two. Where the bar of the box is all that is shown of a member, a
pixel of it is two of a hundred, and that loss shows a pixel fewer in one step of four: told again each time.
"""

from collections import Counter
from dataclasses import dataclass

from .frame import ASKED, SEEN, Look, Operation, Passing, Situation, operation
from .visible import standing, time_stands

STEP = 15  # frames between two boundaries: 0.25 s of game time
MEDIUM = 120  # 2 s
EVENT = 1800  # 30 s
PLAYER = 0  # the owner of what is the player's

DANGER, READY, ENEMY = "danger to the own ship", "own readiness and orders completed", "visible change of the enemy"
GROUPS = (DANGER, READY, ENEMY)

# What an entry makes of a value that is None (the mask's word for what the player cannot see, or a
# thing that has none) at either boundary: it never happened. A value that comes into sight was there
# before, as far as the bot was given; a value that goes out of sight is not said to have changed.
BOTH = "compared only where it is known at both boundaries: newly visible is not newly happened"
WHOLE = "never None: the mask gives the whole list, or the value, at every boundary"
COUNTED = (
    "the list is whole; things of one kind (what is counted by) are told apart by nothing given, so one "
    "gone and one come in the same step is no change"
)


@dataclass(frozen=True)
class Step:
    """Two boundaries with nothing but game time between them (STEP frames, or a request's last step, shorter),
    as the bot could be given them, and which of our crew were losing health in the two steps before (Kept)."""

    before: dict
    after: dict
    falling: frozenset = frozenset()


@dataclass(frozen=True)
class Listed:
    """One entry of the list. reads: every value of the masked observation it looks at ([*]: any place of
    a list); direction: the change it stands for; unknown: what it makes of a None; happened(Step): whether
    it did (None: it cannot fire today, for what is `missing`)."""

    name: str
    group: str
    reads: tuple
    direction: str
    unknown: str = BOTH
    happened: object = None
    missing: str | None = None


# ---- reading two boundaries ----

CHARGE = ("charge", "max_charge")  # a charge bar: the pixels lit, and all of its pixels (visible.py)
# a weapon of ours is charged where its box says so, by the charges it holds, and not where its bar looks full:
# the bar's last pixel is lit half a pixel before (visible._own_weapons)
CHARGES = ("charge_level", "charge_levels")
# the health of one of ours, in the two ways it is shown: the tooltip's whole number, the crew box's bar
HEALTH = ("health", "health_bar")


def lower(before, after):
    return before is not None and after is not None and after < before


def higher(before, after):
    return lower(after, before)


def reached(before, after, full):
    """A thing's value came up to what is full for it, both fields of it known at both boundaries."""
    name, top = full
    known = None not in (before[name], before[top], after[name], after[top])
    return known and before[name] < before[top] and after[name] >= after[top]


def both(before, after, keys):
    """The things of two lists that are in both by `keys`: [(before, after)]."""
    if before is None or after is None:
        return []
    known = {tuple(one[key] for key in keys): one for one in before}
    found = ((known.get(tuple(one[key] for key in keys)), one) for one in after)
    return [(old, new) for old, new in found if old is not None]


def own(step, name, keys):
    return both(step.before["player"][name], step.after["player"][name], keys)


def own_systems(step):
    return own(step, "systems", ("id",))


def own_rooms(step):
    """Our rooms the player sees into at both boundaries."""
    return [(old, new) for old, new in own(step, "rooms", ("id",)) if old["visible"] and new["visible"]]


def own_weapons(step):
    return own(step, "weapons", ("slot", "name"))


def shields(ships, layers="layers"):
    before, after = (ship["shields"] for ship in ships)
    return (before[layers], after[layers]) if before and after else (None, None)


def came(before, after, keys):
    """Whether there are more of some kind (the values of `keys`) in the second list than in the first."""
    if before is None or after is None:
        return False
    kinds = [Counter(tuple(one[key] for key in keys) for one in rows) for rows in (before, after)]
    return bool(kinds[1] - kinds[0])


def theirs(rows):
    return [one for one in rows if one["owner"] != PLAYER]


def ours(rows):
    return [one for one in rows if one["owner"] == PLAYER]


def own_shot_came(step):
    return came(ours(step.before["projectiles"]), ours(step.after["projectiles"]), ("owner", "type"))


def intruders(step):
    """Someone else's crew in the rooms seen into at both boundaries. One that walks from one of them to
    another is the same one; one that walks out of a room not seen into appears."""
    if any(obs["player"]["boarders"] is None for obs in (step.before, step.after)):
        return [], []
    rooms = {new["id"] for _, new in own_rooms(step)}
    return [[one for one in obs["player"]["boarders"] if one["room"] in rooms] for obs in (step.before, step.after)]


def own_crew(observation):
    """Our crew (its drones are not crew, as the game counts it) by what the bot could tell them apart by:
    name and species, and where two share both, their order in the list. The handle is no such thing: it
    is another one once somebody died. Where two alike are told apart by their order alone, the first to
    go leaves its place to the other: that one is gone is seen, the fall of the other's health may not be."""
    out, count = {}, Counter()
    for member in observation["player"]["crew"]:
        if member["drone"]:
            continue
        key = (member["name"], member["species"])
        out[(*key, count[key])] = member
        count[key] += 1
    return out


def crew_gone(step):
    """Count a floor-only body as missing only if its floor can still be seen."""
    floors = {
        side
        for side, ship in enumerate((step.after["player"], step.after["enemy"]))
        if ship is not None and ship["rooms"] is not None
    }
    before = [
        m for m in step.before["player"]["crew"] if not m["drone"] and (m["box"] is not None or m["ship"] in floors)
    ]
    after = [m for m in step.after["player"]["crew"] if not m["drone"]]
    return came(after, before, ("name", "species"))


def losing(before, after):
    """Which of our crew have less health at `after` than at `before`, as far as it is shown: a whole number
    of the tooltip's fewer, or a pixel of the box's bar (HEALTH; either is None where it is not drawn)."""
    old, new = own_crew(before), own_crew(after)
    return frozenset(key for key in new if key in old and any(lower(old[key][name], new[key][name]) for name in HEALTH))


@dataclass(frozen=True)
class Kept:
    """What a step leaves to the next one: who was losing health in it, who they were counted among (the keys
    of own_crew at its end), and who was losing health in the step before it (`lately`; nobody where that step's
    crew was another one)."""

    falling: frozenset
    crew: frozenset
    lately: frozenset = frozenset()


def still_falling(kept, observation):
    """Who was losing health in the step that ended here or in the one before it, as `observation` has them:
    nobody where no step did (kept None), nor where the crew is another one by now. A request between two
    advances may change the list at the same frame (a dismissal); the order two alike are told apart by may
    then name another."""
    if kept is None or kept.crew != frozenset(own_crew(observation)):
        return frozenset()
    return kept.falling | kept.lately


def leaves(kept, before, after):
    """What the step between two boundaries leaves to the next (Kept), `kept` being what the one before left."""
    crew = frozenset(own_crew(after))
    same = kept is not None and kept.crew == frozenset(own_crew(before)) == crew
    return Kept(losing(before, after), crew, kept.falling if same else frozenset())


def enemies(step):
    """The enemy ship at both boundaries, (None, None) when it is not one and the same (its name)."""
    ships = step.before["enemy"], step.after["enemy"]
    return ships if all(ships) and ships[0]["name"] == ships[1]["name"] else (None, None)


def enemy(value):
    """An entry that looks at one enemy ship at both boundaries."""

    def happened(step):
        before, after = enemies(step)
        return before is not None and value(before, after)

    return happened


def enemy_parts(name, keys, value):
    return enemy(lambda before, after: any(value(old, new) for old, new in both(before[name], after[name], keys)))


def changed(name):
    """A field of two things that is another value, both known."""
    return lambda old, new: None not in (old[name], new[name]) and old[name] != new[name]


def turned_on(name):
    return lambda old, new: old[name] is False and new[name] is True


def layers_changed(layers):
    def happened(before, after):
        old, new = shields((before, after), layers)
        return None not in (old, new) and old != new

    return happened


def fired(old, new, shot=False):
    """Whether one of our weapons, aimed and powered at the first of two boundaries, is inferred to have let its charge
    go. Inferred from its bar and the charges it keeps, not from its shots: the bar fell by more than half of a full one
    (it goes to nothing as the weapon fires, and what it charged since is on it; full itself is seen only of a weapon
    that waited: one that fires when it is ready is never full at a boundary), or a kept charge is gone while the
    weapon did not hold all of them (its bar was not full: it stands full only then). The bar is in pixels (CHARGE).
    The shot is made later and leaves the ship up to half a second after. (Told from the shots instead, a firing is
    told late, and steps in which no weapon of ours let one go are told too: 135 of them beside 342 firings,
    scripts/probes/ownfire.py.) What else moves the two:
      a kept charge made   the bar starts again, and the count is higher
      a jump               nothing is aimed
      no power             (0x452058) the weapon fires nothing; its bar falls by 0.1 a frame, 1.5 seconds of charge a
                           step at most, its aim goes in the first update, and at nothing the kept charges go. So
                           one not powered at the first boundary (`powered`, given beside the bar) is never told.
                           Where the power went in the step, the fall is a charge let go only with a `shot`: more
                           of our own shots in space than before (what is not out yet goes with the power). That
                           shot may be another weapon's of ours, or a drone's. How many pixels 1.5 seconds are the
                           screen does not say (the bar's height is of the weapon's time among the ship's weapons,
                           not of seconds), so a fall greater than the power's going could make, which told a
                           charge let go before it while the bar was given in seconds, tells nothing by itself.
      a hack's pulse       (0x451c42) from a full bar: a kept charge fewer, no firing as the bar was full
    A weapon whose power goes and is back within one step is told as one that kept it. On the game, the power put out
    by the game's own order at chosen frames of the step (scripts/probes/depower.py): a charge weapon, a burst laser and
    a chain gun at its fastest (a full charge of 0.99), told where a shot of theirs came out; one that let its
    charge go and whose shots had all left the picture by the boundary is missed.
    A small commitment of a powered chain weapon followed by loss of power is reported as a firing if
    another own projectile appears, and is missed otherwise. The fallback attributes any increase of an own
    projectile type to the weapon."""
    known = (*CHARGE, *CHARGES, "targets", "powered")
    if None in [one[name] for one in (old, new) for name in known] or not old["targets"] or not old["powered"]:
        return False
    if new["charge_level"] > old["charge_level"]:
        return False
    fall = old["charge"] - new["charge"]
    kept = new["charge_level"] < old["charge_level"] and old["charge_level"] < old["charge_levels"]
    if not kept and 2 * fall <= old["max_charge"]:
        return False
    return bool(new["powered"] or shot)


def enemy_drone_came(step):
    ships = enemies(step)
    return ships[0] is not None and (
        came(ships[0]["drones"], ships[1]["drones"], ("name", "type"))
        or (
            step.before["space_drones"] is not None
            and step.after["space_drones"] is not None
            and came(theirs(step.before["space_drones"]), theirs(step.after["space_drones"]), ("owner", "name"))
        )
    )


# ---- the list ----


def panel_edge(step, panel, field, before, after):
    old, new = (obs[panel] for obs in (step.before, step.after))
    return bool(old and new and old[field] is before and new[field] is after)


def panels_clear(step):
    return all(
        obs["windows"] is not None and len(obs["windows"]) == 0 and obs["map"]["open"] is False
        for obs in (step.before, step.after)
    )


def _panel(name, panel, field, *, end=False):
    word = "ended" if end else "usable"
    return Listed(
        f"own_{name}_{word}",
        READY,
        (".windows", ".map.open", f".{panel}.{field}"),
        f"the {panel} panel's {field} indicator turns {'off' if end else 'on'}",
        BOTH,
        lambda step: panels_clear(step) and panel_edge(step, panel, field, end, not end),
    )


def warning(name):
    return Listed(
        f"{name}_warning",
        DANGER,
        (f".warnings.{name}",),
        "the warning appears",
        BOTH,
        lambda step: panel_edge(step, "warnings", name, False, True),
    )


def teleport_ready(step):
    return panels_clear(step) and any(
        panel_edge(step, "teleporter", button, False, True) for button in ("send", "recall")
    )


def mind_ended(step):
    old, new = (obs["mind"] for obs in (step.before, step.after))
    # MindBox::GetCooldownFraction shows progress only while MindSystem::InUse.
    return panels_clear(step) and bool(old and new and old["fill"] is not None and old["fill"] > 0 and new["fill"] == 0)


def drone_edge(step, ended):
    if not panels_clear(step):
        return False
    for old, new in own(step, "drones", ("slot", "name")):
        if ended:
            if any(row[k] is None for row in (old, new) for k in ("deployed", "powered", "dead")):
                continue
            if all(old[k] is v for k, v in (("deployed", True), ("powered", True), ("dead", False))) and (
                new["dead"] is True or new["deployed"] is False or new["powered"] is False
            ):
                return True
        elif old["rebuilding"] is True and new["rebuilding"] is False:
            return True
    return False


LIST = (
    # -- danger to the own ship --
    Listed(
        "projectile_appeared",
        DANGER,
        (".projectiles[*].owner", ".projectiles[*].type"),
        "more projectiles of some owner and type that are not the player's (asteroids included)",
        COUNTED,
        lambda step: came(theirs(step.before["projectiles"]), theirs(step.after["projectiles"]), ("owner", "type")),
    ),
    Listed(
        "own_hull_lower",
        DANGER,
        (".player.hull",),
        "lower",
        WHOLE,
        lambda step: lower(step.before["player"]["hull"], step.after["player"]["hull"]),
    ),
    Listed(
        "own_shield_lower",
        DANGER,
        (".player.shields", ".player.shields.layers"),
        "lower",
        BOTH,
        lambda step: lower(*shields((step.before["player"], step.after["player"]))),
    ),
    Listed(
        "own_super_shield_lower",
        DANGER,
        (".player.shields", ".player.shields.super"),
        "lower",
        BOTH,
        lambda step: lower(*shields((step.before["player"], step.after["player"]), "super")),
    ),
    Listed(
        "own_system_damaged",
        DANGER,
        (".player.systems[*].id", ".player.systems[*].health"),
        "a system's health lower",
        WHOLE,
        lambda step: any(lower(old["health"], new["health"]) for old, new in own_systems(step)),
    ),
    Listed(
        "own_system_ioned",
        DANGER,
        (".player.systems[*].id", ".player.systems[*].ion_locks"),
        "a system's ion locks higher",
        WHOLE,
        lambda step: any(higher(old["ion_locks"], new["ion_locks"]) for old, new in own_systems(step)),
    ),
    Listed(
        "own_fire_higher",
        DANGER,
        (".player.rooms[*].id", ".player.rooms[*].visible", ".player.rooms[*].fires"),
        "more fires in a room seen into at both boundaries",
        BOTH,
        lambda step: any(higher(old["fires"], new["fires"]) for old, new in own_rooms(step)),
    ),
    Listed(
        "own_breach_higher",
        DANGER,
        (".player.rooms[*].id", ".player.rooms[*].visible", ".player.rooms[*].breaches"),
        "more breaches in a room seen into at both boundaries",
        BOTH,
        lambda step: any(higher(old["breaches"], new["breaches"]) for old, new in own_rooms(step)),
    ),
    Listed(
        "intruder_appeared",
        DANGER,
        (
            *(".player.rooms[*].id", ".player.rooms[*].visible"),
            *(".player.boarders[*].room", ".player.boarders[*].species"),
        ),
        "more of another ship's crew, by species, in the rooms seen into at both boundaries",
        "a room that comes into sight, or goes out of it, is left out with who is in it; "
        "one gone and one of its species come in the same step is no change",
        lambda step: came(*intruders(step), ("species",)),
    ),
    Listed(
        "own_crew_losing_health",
        DANGER,
        tuple(f".player.crew[*].{name}" for name in ("name", "species", "drone", *HEALTH)),
        "a crew member's health lower than at the boundary before, and not lower in the two steps before that: a "
        "whole number of its tooltip's fewer, or a pixel of its box's bar",
        "the number is None where the member's picture cannot be pointed at, the bar where it has no box; one "
        "that comes into the list has no boundary before",
        lambda step: bool(losing(step.before, step.after) - step.falling),
    ),
    Listed(
        "own_crew_gone",
        DANGER,
        (
            ".player.rooms",
            ".enemy.rooms",
            *(f".player.crew[*].{name}" for name in ("name", "species", "drone", "box", "ship")),
        ),
        "a crew member no longer in the list",
        "a missing unboxed member cannot be confirmed on an undrawn floor",
        crew_gone,
    ),
    *(warning(name) for name in ("sun", "pulsar", "pds")),
    # -- own readiness and orders completed --
    Listed(
        "own_weapon_charged",
        READY,
        tuple(f".player.weapons[*].{name}" for name in ("slot", "name", *CHARGES)),
        "a weapon holds every charge it can, which it did not before",
        WHOLE,
        lambda step: any(reached(old, new, CHARGES) for old, new in own_weapons(step)),
    ),
    Listed(
        "own_weapon_fired",
        READY,
        (
            *(f".player.weapons[*].{name}" for name in ("slot", "name", *CHARGE, *CHARGES, "targets", "powered")),
            *(".projectiles[*].owner", ".projectiles[*].type"),
        ),
        "the charge bar of a weapon that is aimed and powered: lower by more than half of its height, or a kept "
        "charge fewer; where its power went in the step, only with more of our own shots",
        WHOLE,
        lambda step: any(fired(old, new, own_shot_came(step)) for old, new in own_weapons(step)),
    ),
    Listed(
        "ftl_charged",
        READY,
        (".player.ftl_charge", ".player.ftl_charge_max"),
        "the drive's charge bar reaches its full length, which it has once the drive is charged",
        WHOLE,
        lambda step: reached(step.before["player"], step.after["player"], ("ftl_charge", "ftl_charge_max")),
    ),
    Listed(
        "own_crew_arrived",
        READY,
        (),
        "a crew member reaches the room it was sent to",
        missing="where a crew member was sent is not in the observation",
    ),
    Listed(
        "own_system_repaired",
        READY,
        tuple(f".player.systems[*].{name}" for name in ("id", "health", "max_health")),
        "a system's health reaches its full health",
        WHOLE,
        lambda step: any(reached(old, new, ("health", "max_health")) for old, new in own_systems(step)),
    ),
    Listed(
        "own_fire_out",
        READY,
        (".player.rooms[*].id", ".player.rooms[*].visible", ".player.rooms[*].fires"),
        "the fires in a room seen into at both boundaries down to none",
        BOTH,
        lambda step: any(lower(old["fires"], new["fires"]) and new["fires"] == 0 for old, new in own_rooms(step)),
    ),
    Listed(
        "own_breach_sealed",
        READY,
        (".player.rooms[*].id", ".player.rooms[*].visible", ".player.rooms[*].breaches"),
        "the breaches in a room seen into at both boundaries down to none",
        BOTH,
        lambda step: any(
            lower(old["breaches"], new["breaches"]) and new["breaches"] == 0 for old, new in own_rooms(step)
        ),
    ),
    Listed(
        "intruders_gone",
        READY,
        (".player.intruder_alert",),
        "the intruder alert (the screen's own, for the whole ship) goes out",
        WHOLE,
        lambda step: step.before["player"]["intruder_alert"] and not step.after["player"]["intruder_alert"],
    ),
    _panel("cloak", "cloak", "lit"),
    _panel("cloak", "cloak", "on", end=True),
    _panel("hacking", "hacking", "lit"),
    _panel("hacking", "hacking", "pulse", end=True),
    _panel("mind_control", "mind", "lit"),
    Listed(
        "own_mind_control_ended",
        READY,
        (".windows", ".map.open", ".mind.fill"),
        "the active mind control gauge disappears",
        BOTH,
        mind_ended,
    ),
    Listed(
        "own_teleporter_usable",
        READY,
        (".windows", ".map.open", ".teleporter.send", ".teleporter.recall"),
        "a send or recall button lights",
        BOTH,
        teleport_ready,
    ),
    _panel("battery", "battery", "lit"),
    _panel("battery", "battery", "on", end=True),
    *(
        Listed(
            f"own_drones_{word}",
            READY,
            (".windows", ".map.open", *(f".player.drones[*].{key}" for key in ("slot", "name", *keys))),
            direction,
            BOTH,
            lambda step, ended=word == "ended": drone_edge(step, ended),
        )
        for word, keys, direction in (
            ("usable", ("rebuilding",), "a slot finishes rebuilding"),
            ("ended", ("powered", "dead", "deployed"), "a working drone dies, depowers or withdraws"),
        )
    ),
    # -- visible changes of the enemy --
    Listed(
        "enemy_hull_lower",
        ENEMY,
        (".enemy", ".enemy.name", ".enemy.hull"),
        "lower",
        WHOLE,
        enemy(lambda before, after: lower(before["hull"], after["hull"])),
    ),
    Listed(
        "enemy_shield_changed",
        ENEMY,
        (".enemy", ".enemy.name", ".enemy.shields", ".enemy.shields.layers"),
        "layers lower or higher",
        BOTH,
        enemy(layers_changed("layers")),
    ),
    Listed(
        "enemy_super_shield_changed",
        ENEMY,
        (".enemy", ".enemy.name", ".enemy.shields", ".enemy.shields.super"),
        "layers lower or higher",
        BOTH,
        enemy(layers_changed("super")),
    ),
    Listed(
        "enemy_system_condition",
        ENEMY,
        (".enemy", ".enemy.name", ".enemy.systems[*].id", ".enemy.systems[*].condition"),
        "a system's condition another one",
        WHOLE,
        enemy_parts("systems", ("id",), changed("condition")),
    ),
    Listed(
        "enemy_system_ioned",
        ENEMY,
        (".enemy", ".enemy.name", ".enemy.systems[*].id", ".enemy.systems[*].ioned"),
        "a system ioned, or no longer",
        WHOLE,
        enemy_parts("systems", ("id",), changed("ioned")),
    ),
    Listed(
        "enemy_system_hacked",
        ENEMY,
        (".enemy", ".enemy.name", ".enemy.systems[*].id", ".enemy.systems[*].hacked"),
        "a system hacked, or no longer",
        WHOLE,
        enemy_parts("systems", ("id",), changed("hacked")),
    ),
    Listed(
        "enemy_cloak_changed",
        ENEMY,
        (".enemy", ".enemy.name", ".enemy.cloaked"),
        "cloaked, or no longer",
        WHOLE,
        enemy(changed("cloaked")),
    ),
    Listed(
        "enemy_jumping", ENEMY, (".enemy", ".enemy.name", ".enemy.jumping"), "set", WHOLE, enemy(turned_on("jumping"))
    ),
    Listed(
        "enemy_drone_appeared",
        ENEMY,
        (
            *(".enemy", ".enemy.name", ".enemy.drones[*].name", ".enemy.drones[*].type"),
            *(".space_drones[*].owner", ".space_drones[*].name"),
        ),
        "more of the enemy's drones out, or more drones in space that are not the player's",
        COUNTED,
        enemy_drone_came,
    ),
    Listed(
        "enemy_destroyed",
        ENEMY,
        (".enemy", ".enemy.name", ".enemy.destroyed"),
        "set",
        WHOLE,
        enemy(turned_on("destroyed")),
    ),
    Listed(
        "enemy_weapon_charged",
        ENEMY,
        (".enemy", ".enemy.name", *(f".enemy.weapons[*].{name}" for name in ("slot", "name", *CHARGE))),
        "a weapon's charge bar reaches its full length, where the sensors show it (its last pixel is lit from "
        "30 parts in 31 of the charge)",
        "None while no bar is drawn by it; one that comes into sight charged was charged before, "
        "as far as the bot was given",
        enemy_parts("weapons", ("slot", "name"), lambda old, new: reached(old, new, CHARGE)),
    ),
)


def changes(step):
    """The names of the listed changes of one step, in the order of LIST."""
    return tuple(entry.name for entry in LIST if entry.happened is not None and entry.happened(step))


# ---- where the game itself stops ----


def stands(observation):
    return standing(
        observation["windows"],
        observation["event"] is not None,
        observation["gameover"],
        observation["player"]["jumping"],
    )


def waiting(observation):
    """Whether a WAIT runs: with no window open, Escape closes nothing it could (`can`, visible.refusal): the
    star map stands open and is waiting. (None for `can`: recorded before it was given.)"""
    others = [window for window in observation["windows"] if window != "choice"]
    return not others and observation["can"] is not None and not observation["can"]["close"]


def wait_over(before, after):
    """Whether a WAIT ran at the first of two boundaries and does not at the second."""
    return waiting(before) and not waiting(after)


def over_arrival(before, after, extra_frames):
    """A wait can use the bridge's allowance. A flight's landing can hold the request for one more loop."""
    return wait_over(before, after) or (
        extra_frames == 1 and before["player"]["jumping"] and not after["player"]["jumping"]
    )


def game_stop(before, after):
    """Where the game stops a step, whichever kind of advance it is of, or None. An arrival is the ship no
    longer jumping, or a WAIT that is over, at the boundary at which that shows: up to STEP - 1 frames
    after it happened, by design (every stop that is not the game's own is at a boundary, and the game does
    not end a step for an arrival)."""
    if why := stands(after):
        return why
    arrived = before["player"]["jumping"] and not after["player"]["jumping"]
    return "arrival" if arrived or wait_over(before, after) else None


# ---- the requests ----


class PassTime(Operation):
    """Let game time pass and nothing else: no input, and no loop of the game's with the bridge's pause on
    (the game's own pauses inside them: the module text)."""

    result = SEEN
    time = ASKED
    frames = None  # the cap
    list_stops = False  # whether a listed change stops it
    # Whether the count of the requests of one pause starts again after it (owner, 2026-12-01). The count is no
    # part of the environment: the learning plan's limit reads this.
    ends_pause = True

    def request(self, _raw):
        yield Situation(time_stands)
        return Passing(self.kind, self.frames, STEP, self.look, stands, over_arrival)

    def look(self, before, after, kept):
        seen = changes(Step(before, after, still_falling(kept, before))) if self.list_stops else ()
        left = leaves(kept, before, after)
        return Look(game_stop(before, after) or ("listed" if seen else None), seen, left)


@operation
@dataclass
class AdvanceFrame(PassTime):
    """One update of the game. It is one of a pause's requests, and the pause goes on."""

    kind = "advance_frame"
    frames = 1
    ends_pause = False


@operation
@dataclass
class AdvanceShort(PassTime):
    """0.25 s of game time."""

    kind = "advance_short"
    frames = STEP


@operation
@dataclass
class AdvanceMedium(PassTime):
    """2 s of game time, whatever happens in them but what stops the game."""

    kind = "advance_medium"
    frames = MEDIUM


@operation
@dataclass
class AdvanceEvent(PassTime):
    """Game time until a listed change, 30 s at most."""

    kind = "advance_event"
    frames = EVENT
    list_stops = True
