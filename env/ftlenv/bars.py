"""What the game's own power rules say a power input does, from what the screen shows.

The environment gives a power key whatever this says, and takes the game's answer. This is held beside that
answer (operations.py, the holds "formula"): where the two differ one of them is misread, and that is a fault.
Nothing is decided by it. Where what the screen does not show would decide (whether a drone that is not out
could be sent out, Drone::CanBeDeployed; the shots a weapon without missiles has queued; the battery power
the weapons and the drones have left over from a loaded run, once the ship has a battery) it says None: not
determined by what is shown.

Read from the binary: SystemBox::MouseClick 0x5786d0 and MouseRightClick 0x578800 (locked: nothing), ShipSystem::
IncreasePower 0x64b550 and DecreasePower 0x64b5d0 (locked or a subsystem: nothing), and what each kind of
system does with the bar: ShipSystem 0x649570/0x649350, Shields 0x645420/0x6454d0, WeaponSystem 0x653070/
0x652fb0, DroneSystem 0x6413c0/0x640910; a slot's own key, WeaponControl::SelectArmament 0x593020 and
DroneControl::SelectArmament 0x5128f0, over WeaponSystem::PowerWeapon 0x653dc0 and DroneSystem::PowerDrone
0x640fe0; what the reactor and the battery give, PowerManager::IncreasePower 0x644c90 and DecreasePower 0x644c00.
"""

SHIELDS, WEAPONS, DRONES = 0, 3, 4  # the systems whose keys do something else with a bar


class Bars:
    """The bars of our ship as a state shows them, moved as the game's rules say."""

    def __init__(self, player, system):
        """player: the state's own ship; system: the id of the system whose bars move."""
        found = next(one for one in player["systems"] if one["id"] == system)
        self.id, self.parts, self.missiles = system, player["drone_parts"], player["missiles"]
        self.power, self.capacity, self.bonus = found["power"], found["capacity"], found["bonus_power"]
        self.battery, self.max = found["battery_power"], found["max_power"]
        self.manned = found["effective_power"] - self.bars  # what GetEffectivePower counts besides (0x649a50)
        self.locked = found["ion_locks"] == -1 or found["ion_locks"] > 0 or found["hack"] > 1
        self.subsystem = found["subsystem"]
        reactor = player["reactor"]
        self.used, self.reactor = reactor["used"], reactor["max"]
        self.cells, self.cells_all = reactor["battery"], reactor["battery_max"]
        self.left_over = self.cells_all > 0 or self.cells > 0 or any(s["battery_power"] for s in player["systems"])
        # what a weapon or drone needs of the reactor: what a crew member gives it is not asked
        kept = {WEAPONS: "weapons", DRONES: "drones"}.get(system)
        self.items = [
            {
                **{name: item[name] for name in ("powered", "deployed", "destroyed_timer", "missiles") if name in item},
                "needs": item["power"] - item["bonus_power"],
            }
            for item in (player[kept] if kept else ())
        ]

    @property
    def bars(self):
        """As the game counts a system's (ShipSystem::IncreasePower 0x64b5b4)."""
        return self.power + self.bonus + self.battery

    @property
    def on(self):
        return [item["powered"] for item in self.items]

    # -- the reactor and the battery --
    def _take(self, bars):
        """PowerManager::IncreasePower: the reactor's bars first, then the battery's."""
        spare = self.reactor - self.used + self.cells_all - self.cells
        if spare < bars or self.power + bars > self.capacity:
            return False
        for _ in range(bars):
            if self.reactor > self.used:
                self.power, self.used = self.power + 1, self.used + 1
            elif self.cells < self.cells_all:
                self.battery, self.cells = self.battery + 1, self.cells + 1
        return True

    def _raise(self, bars):
        """ShipSystem::ForceIncreasePower and RawIncreasePower."""
        return self.bars + bars <= self.max and self._take(bars)

    def _drop(self):
        """PowerManager::DecreasePower: one bar, the battery's first."""
        if self.battery > 0:
            self.battery, self.cells = self.battery - 1, self.cells - (self.cells > 0)
            return True
        if self.power > 0:
            self.power, self.used = self.power - 1, self.used - 1
            return True
        return False

    # -- one weapon or drone --
    def _power(self, item):
        """WeaponSystem::PowerWeapon and DroneSystem::PowerDrone of an unpowered one, and the walks over them
        (0x6530cd, 0x641427), which ask the same. -> True, False, None (not determined)."""
        left_over = self.left_over and item["needs"] > 0  # what is left over goes first, and is not shown
        unknown = False
        if self.id == DRONES:
            if not item["deployed"]:
                if self.parts <= 0:
                    return False
                unknown = True  # Drone::CanBeDeployed
            if item["destroyed_timer"] > 0:  # Drone::Rebuilding
                return False
        elif item["missiles"] > 0 and self.missiles <= 0:
            unknown = True  # ProjectileFactory::QueuedShots
        if item["needs"] > self.max - self.power:
            return False
        before = (self.power, self.battery, self.used, self.cells)
        takes = item["needs"] <= 0 or self._raise(item["needs"])
        if unknown or left_over:
            self.power, self.battery, self.used, self.cells = before
            # what is left over could stand in for bars that are not there; the rest only takes away
            return None if takes or left_over else False
        if takes:
            item["powered"] = True
        return takes

    def _first_on(self):
        """The first unpowered one that takes its bars (the weapons' and the drones' own key)."""
        for item in self.items:
            if item["powered"]:
                continue
            took = self._power(item)
            if took is not False:
                return took
        return False

    def _last_off(self):
        """WeaponSystem and DroneSystem::ForceDecreasePower(1): from the last, until a bar is given back."""
        left = 1
        for item in reversed(self.items):
            if item["powered"]:
                left -= item["needs"]
                if all(self._drop() for _ in range(item["needs"])):
                    item["powered"] = False
            if left <= 0:
                return True
        return False

    # -- the inputs --
    def key(self, up):
        """The system's key, one bar up or down. -> True: something moves; False: nothing; None."""
        before = (self.bars, self.on)
        if self.locked or self.subsystem:
            return False
        if self.id in (WEAPONS, DRONES):
            if up and self._first_on() is None:
                return None
            if not up:
                self._last_off()
        elif self.id == SHIELDS and up:
            bars = 2 - (self.bars + self.manned) % 2
            if bars <= self.max - self.bars - self.manned:
                self._take(bars)
        elif self.id == SHIELDS:
            self._drop()
            if (self.bars + self.manned) % 2 and (self.power + self.battery) % 2:
                self._drop()
        elif up:
            self._raise(1)
        else:
            self._drop()
        return (self.bars, self.on) != before

    def slot(self, place):
        """The own key of an unpowered weapon or drone: it is powered (True), or not (False), or None."""
        item = self.items[place]
        if self.locked or self.max - self.bars - self.manned < item["needs"]:
            return False
        if self.id == WEAPONS and item["missiles"] > 0 and self.missiles < 1:
            return False  # (asked before PowerWeapon's own question, and without the queued shots)
        return self._power(item)
