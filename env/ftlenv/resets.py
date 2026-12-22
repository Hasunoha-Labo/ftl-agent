"""The resets of the game's generator in a branch that mixes its number into them (kinds.MIXED, MIXED_NULL). What
the bridge does is mixed_seed and mixed_reset of vanilla/vbridge.cpp; here is the same arithmetic, and what holds
every reset of such a run to it where the run ends (fault).

The game passes a seed to srandom32 and the generator's state is that number. In these branches the state is
mixed(seed, key) instead, where key is made from the branch's number (key_of) and stands on the record's first line
("mix"). Nothing else goes into it. The seeds the game keeps in its memory stay what they are: of such a run, from
the position on, a stored seed no longer says what will be built from it (mixed(seed, key) does).
"""

import hashlib

SEED_BITS = 0x7FFFFFFF  # what a seed of the game has: random32 gives a state >> 33
IDENTITY = "00000000"  # the key that leaves every seed as the game passed it: a null branch's
# where srandom32 returns to -> whose reset it is: the calls that can come after the start of a run
CALLERS = {
    0x4BF54D: "ShipManager::SelectRandomCrew",
    0x5F985A: "EventGenerator::GetBaseEvent",
    0x613EEF: "ShipGenerator::CreateShip",
    0x61B11C: "StarMap::SetupNoFuel",
    0x61F0FC: "StarMap::GenerateMap",
    0x630659: "WorldManager::RetrieveShipList (.constprop)",
    0x630B29: "WorldManager::RetrieveShipList",
}
# the calls before a run's first decision, or out of a save: none can come in a branch after its position
OTHERS = {
    0x41CCA3: "CApp::OnInit",
    0x61FC61: "StarMap::NewGame",
    0x62541C: "StarMap::LoadGame (the sector tree)",
    0x625556: "StarMap::LoadGame (the sector's map)",
}


def key_of(number):
    """The key of a branch, eight hex digits, from its number (the sixteen hex digits it writes): the low 31 bits of
    the first 32-bit word, the high byte first, of a SHA-256 digest."""
    found = hashlib.sha256(f"ftl branch resets {number}".encode()).digest()
    return f"{int.from_bytes(found[:4], 'big') & SEED_BITS:08x}"


def _scattered(seed, first, second):
    seed ^= seed >> 16
    seed = seed * first & SEED_BITS
    seed ^= seed >> 16
    seed = seed * second & SEED_BITS
    return seed ^ seed >> 16


def mixed(seed, key):
    """What the generator is set to for the seed the game passed. key: the number of the eight hex digits. One to
    one on the 31 bits of a seed for each key; with key 0 the seed itself. A 32nd bit is left as it is."""
    inside = _scattered(seed & SEED_BITS, 0x05EBCA6B, 0x42B2AE35) ^ key
    return seed & ~SEED_BITS | _scattered(inside, 0x7ED1B41D, 0x25CB9243)


def told(reading):
    """The resets a reading of the bridge tells of (lua/readings.lua, resets), in order:
    [frame, who asked for it, the seed passed, the seed given]."""
    out = []
    for item in filter(None, reading["all"].split(";")):
        frame, caller, passed, given = item.split(":")
        caller = int(caller, 16)
        name = CALLERS.get(caller) or f"{caller:x}"
        out.append([int(frame), name, int(passed, 16), int(given, 16)])
    return out


def summary(reading):
    """One reset reading, from the last reply of a frozen game or a read at a normal ending."""
    counts = {name: reading[name] for name in ("old_generator", "lost", "called", "foreign")}
    return {"mix": reading["key"], **counts, "each": told(reading)}


def fault(summary, mix):
    """What is wrong with the resets a run's summary tells of, in words, or None. mix: the key the record's first
    line names. Every reset must be one that can come in play, of a seed the game draws, given as mixed gives it.

    Their number is held to the handler's own count of its calls ("called"), which it keeps apart from the list. That
    shows a row lost on the way (by the list's reader, a file cut, an edit of one of the two); it shows nothing of a
    record whose list and count were both rewritten, nor of a reset that did not come through the handler. "foreign":
    the calls from another thread than the one that put the handler there; its list and its counts are no one's then."""
    found = summary.get("resets")
    if not isinstance(found, dict) or set(found) != {"mix", "old_generator", "lost", "called", "foreign", "each"}:
        return f"what became of the resets is not told: {found!r:.100}"
    if found["mix"] != mix:
        return f"the resets were mixed with {found['mix']!r}, the first line says {mix!r}"
    if found["old_generator"] is not False or found["lost"] != 0:
        return f"old generator {found['old_generator']!r}, resets not written down {found['lost']!r}"
    if type(found["foreign"]) is not int or found["foreign"] != 0:
        return f"resets asked for by another thread: {found['foreign']!r}"
    if type(found["called"]) is not int or found["called"] != len(found["each"]) + found["lost"]:
        return f"{len(found['each'])} resets are written down of {found['called']!r} calls"
    for frame, name, passed, given in found["each"]:
        where = f"the reset at frame {frame} by {name}"
        if name not in CALLERS.values():
            return f"{where}: {OTHERS.get(int(name, 16), 'no call that is known')}, which comes in no branch"
        if type(passed) is not int or not 0 <= passed <= SEED_BITS:
            return f"{where}: {passed!r} is no seed the game draws (31 bits)"
        if given != mixed(passed, int(mix, 16)):
            return f"{where}: the seed {passed:x} was given as {given:x}"
    return None
