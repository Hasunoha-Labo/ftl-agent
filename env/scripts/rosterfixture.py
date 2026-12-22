"""Test fixtures of the crew's operations and the distress signal, never used for results: what is written into the
running game, by the name it has in the environment's `fixture`. A run that was written to says so on its record's
first line and in its summary (runner.play), and is counted by neither report.py nor runs.py.

  crew [RACE,...]  crew members of these races join right after the start, through the game's own
                   CompleteShip::AddCrewMember (an empty name: the game picks one), so that a
                   crew-reward event can bring a ninth and a Crystal can be had;
  waiting PLACE    the crew member at this place of the crew list dies right after the start as one
                   does with a clone bay (CrewMember::SetCloneReady, Kill): it waits, never cloned;
  aboard RACE      one of this race joins us aboard the first enemy ship met, the same function on
                   that ship as an intruder; a Crystal with its ability charged
                   (CrystalAlien::ResetPower), in a room without doors if the ship has one
                   (CrewMember::SetRoom);
  fuel N           the ship's fuel written right after the start (ShipManager::fuel_count).
"""

import json

from vgame import VanillaEnv

# CompleteShip::AddCrewMember(std::string race, std::string name, bool intruder), its two strings made with
# the game's own std::string constructor
JOIN = """
local G = _G.Game
local function text(value)
    local at = native_call(G.sym("operator new(unsigned long)"), "l", #value + 1)
    for i = 1, #value do mem_write(at + i - 1, "u8", value:byte(i)) end
    mem_write(at + #value, "u8", 0)
    local cell = native_call(G.sym("operator new(unsigned long)"), "l", 8)
    local string = "std::basic_string<char, std::char_traits<char>, std::allocator<char> >"
    native_call(G.sym(string .. "::basic_string(char const*, std::allocator<char> const&)"), "v", cell, at, cell)
    return cell
end
local add = G.sym("CompleteShip::AddCrewMember(std::string, std::string, bool)")
local function join(ship, race, intruder)
    if native_call(add, "l", bridge_addr(ship), text(race), text(""), intruder) == 0 then
        error("the game added no " .. race)
    end
end
"""
CREW = JOIN + "for _, race in ipairs({%s}) do join(G.app().world.playerShip, race, false) end return true"
ABOARD = (
    JOIN
    + """
local race, room = %s, %d
local enemy = G.app().world.playerShip.enemyShip
join(enemy, race, true)
local list = enemy.shipManager.vCrewList
local member = list[list:size() - 1]
if race == "crystal" then
    native_call(G.sym("CrystalAlien::ResetPower()"), "v", G.addr(member))
end
if room >= 0 then
    native_call(G.sym("CrewMember::SetRoom(int)"), "v", G.addr(member), room)
end
return true
"""
)
WAITING = """
local G = _G.Game
local at = G.addr(G.player(G.app().world).vCrewList[%d])
native_call(G.sym("CrewMember::SetCloneReady(bool)"), "v", at, true)
native_call(G.sym("CrewMember::Kill(bool)"), "v", at, false)
return true
"""
FUEL = "_G.Game.player(_G.Game.app().world).fuel_count = %d return true"


class RosterEnv(VanillaEnv):
    """VanillaEnv that writes its fixture as each run starts."""

    def __init__(self, *args, fixture=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixture, self.boarded = fixture, False

    def reset(self, seed):
        self.boarded = False
        raw = super().reset(seed)
        written = self.fixture or {}
        if "crew" in written:
            self.write("crew", CREW % ",".join(json.dumps(race) for race in written["crew"]))
        if "waiting" in written:
            self.write("waiting", WAITING % written["waiting"])
        if "fuel" in written:
            self.write("fuel", FUEL % written["fuel"])
        return self.observe() if written else raw

    def step(self, frames, *args, **kwargs):
        """One of ours put aboard the first enemy ship met, before the first step in its sight."""
        if "aboard" not in (self.fixture or ()) or self.boarded:
            return super().step(frames, *args, **kwargs)
        raw = self.current()
        enemy = raw.get("enemy")
        if enemy and enemy["hostile"] and not raw["windows"]:
            self.boarded = True
            reached = {room for door in enemy["doors"] for room in (door["room1"], door["room2"])}
            rooms = [room["id"] for room in enemy["rooms"] if room["id"] not in reached]
            self.write("aboard", ABOARD % (json.dumps(self.fixture["aboard"]), rooms[0] if rooms else -1))
        return super().step(frames, *args, **kwargs)
