"""The frame every operation of a player sits on: one way to write an operation, one executor.

An operation is a class in ftlenv/operations.py. It declares; it never talks to the game. The
executor here (perform) is the only code that sends a request's inputs and the only place that
sorts what came of it. A request ends in one of these ways and no other:

  done       the value the operation returns;
  refused    ActionError with a reason, decided from the observation before any input: the game
             is left as it was (no key, no pointer, no loop). A refusal may stand for an input the game
             takes and then undoes by itself, where that is read in the binary and shown on the game
             (visible.escape_closes): its text then says so, and not that the game ignores the input;
  declined   ActionError with a reason too, but said by the game: a watched input changed nothing,
             what was asked for does not stand, and the whole state right after it was shown equal to
             the state right before it; for an order, the checked click changed no destination marks in the final
             parked picture. The one refusal that can follow an input, and only through
             this proof;
  game froze GameFrozen: native crew selection cannot return. The run ends in defeat. Its evidence goes only
             into the record, and the unanswered request supplies no result to the bot;
  fault      GameError (ReadingFailed, CommandFailed, Misdeclared): the environment's, counted, the
             run ends. After a fault an operation sends nothing more to the game: no input, no
             parking of the pointer, no loop (a script stops at the step that failed, before
             whatever that step had still to give). Its state is the evidence. The runner may then
             take its picture of the screen (runner.play: its last act on a run whose record is
             closed); nothing after the fault is recorded as part of the run, and the process that
             ended in a fault plays no other run. Its text is the same in every play of the run: no
             address of the game's is in it;
  not shown  NotShown: the request named something by a handle the bot was not given at this
             decision, or that is not what it was given any more (below). No input;
  malformed  Malformed, before anything else: the request is not one at all (no such type, a field
             missing, unknown or of the wrong type). The caller's error, and no word about the game.
  What the bot is given of these (runner.perform, `results`) is the value done; that the request was refused
  or declined, with the reason's one word; that it named what is not shown; and for a malformed one its text,
  which is of the request alone. Of a request refused before any input, and of one not shown, it is a function
  of what the bot was shown and of the request. Of one declined after its input, it is a function of that and
  of what the game then shows, which is the answer a player would get: nothing changed (the proof says it of
  the whole state for a declined input). For a crew order, the anonymous destination marks of the
  member's ship decide the word after its parked picture. Equal marks mean the order changed nothing that is shown,
  including a member already bound there, one stunned at its slot, a full room or no path.
  The texts of refusals, declines
  and not shown are made from the raw state, as is the list of what a declined request's inputs changed
  (ActionError.turned): they are evidence, in the record beside the results and not in them (`evidence`),
  and no bot is given any of it.
  Once the script is sent no path gives a refusal, but a decline through its proof (Request.decline,
  which alone answers one): anything of the kind raised or returned after it is Misdeclared
  (Request.run).

How a request runs
------------------
1. The observation the request is decided from: the state the last answer carried, when it was
   the whole state (between two commands the game runs neither a loop nor a picture, below, so it is the
   state now; the first
   request of a decision starts from the decision's own state). Else a new one (`sees`: of which
   sections). Either way it has passed FTLEnv._take: a part the collector could not read is named
   in the state's `errors` and is a fault before request() is asked anything. request() is handed
   the sections its operation says it sees and no other (Given), so a section that was not read is
   never taken for a thing that is not there; and a field it asks for that the state lacks is a
   fault (ReadingFailed), never a refusal: raised where the state is asked, and nowhere else, so
   that an error in an operation's own code stays one (the runner's harness_error).
2. `request(raw)`, a generator, in the operation's own order of checks. It may yield
     Refuse(reason, why)   refused when `why` is a text;
     Situation(rule)       refused with reason "situation" when the game would not take the request
                           now. `rule` names an entry of the bot's `can` (visible.ACTIONS),
                           "upgrade" (the bot's upgrades_allowed) or is a function of raw. With a
                           Gate, the game's own reading of the same conditions is held against the
                           rule: where the rule lets the request through, as the script's first
                           step, before any input (a reading that shows otherwise stops it there:
                           a fault, for the bot was told it could);
     Hold(name, problem)   a fault when `problem` is a text;
     Read(name, **args)    a reading of the game (lua/readings.lua; reads only), sent back in;
   and returns Done(value), done as it stands with no input, or a Plan.
3. The Plan is the whole script (the steps below), written before the first input and sent in one
   command. The game's side (lua/frame.lua) runs the steps and nothing else: no step can add an
   input or a loop. The loops that deliver the inputs are therefore the plan's own count, and the
   answer's count is held to it: a different count is a fault. Nothing read after the first input
   can change an input: what follows the script can hold and let game time pass, and nothing else.
   A request whose later inputs depend on what shows only once an earlier one has opened something
   is two requests.
   A frame of the game's is its events, its loop, its picture. The bridge has one place in it, where the game
   takes a player's input: at the end of the events (main.lua, BEFORE_LOOP). Every state the bridge reads and
   every input it gives is there, whatever command it belongs to: a script's readings, inputs and answer, after
   every loop of it too, a step's answer, an observation, a reading by name, a run's first state. (What comes
   before that state, the start, is no request and has a place of its own: main.lua, start_loop.) So what is
   read has been drawn, the next loop is the first thing an input meets, and between an answer and the next
   command's first input the game runs neither a loop nor a picture. An input that makes the game delete
   something is followed by a loop before the next input, the parking too (a purchase that replaces a system;
   the game's side stops any other there, a fault: frame.lua, holds_deleted). What the picture does to the game (it
   draws from the generator for what it animates, ends the ship's jump, sets buttons' active bits, opens the
   crew manifest's question) is done before the state that shows it is read.
4. One answer comes back with the state after the script. A script that stopped (an input that
   would go elsewhere, a thing the game did not select, a reading that shows otherwise) is a fault.
5. `after(raw, got)`, a generator: Hold(...) for what the state must now show, and Advance(...)
   for game time the request exists to let pass (a jump's flight, a wait). An Advance is not a
   count of loops: it is unpaused time under a stop rule, and it too is stated in the Plan before
   the first input. The value it returns is the request's result.

A request that is game time and nothing else (ftlenv/advance.py) returns a Passing in the place of a
Plan: no input, no script, steps of game time under a stop rule and a cap that stand before any frame
runs (passage). An operation says whether game time passes with it at all (`time`).

Every whole state a script takes is looked at where it is received, in the game, before the next
input (frame.lua, unfit): a part of it the collector could not read stops the script, and no
declaration may let `.errors` come or go.

No decision is taken, and no input given, while an arrival is pending and the ship is not jumping
(decidable; main.lua, arrival_pending): for one loop after a wait, and for one after a flight, the
game's buttons and keys are live and any input that makes it loop completes the arrival, or escapes
what the game would have said in that loop.
Whatever lets game time pass goes on until none is pending (main.lua, a step's stop rule: an
operation's Advance and the runner's own step are both such steps), whatever interrupted it, for as
many frames as its caller's cap leaves; a decision or a request met in it is a fault (decidable), and
the interpreter gives no input in it (frame.lua, across). No operation has a refusal of its own for it.

Steps (each a function below)
-----------------------------
  key(hotkey | code=, to=)       a key, given only if the game would send it to `to`
  point(at, loops=, to=)         the pointer at a named thing (lua/targets.lua computes the point
                                 at that moment from the game's memory), `loops` loops, then the
                                 game's own selection read back: no click unless it is that thing
  click(button, to=)             the button at the point last pointed at
  press(carries=, to=)           the left button down at the point last pointed at (begins a drag), and
  release(carries=, to=)         up at the point last pointed at: between the two the script points, at
                                 least once, reads and lets loops run, and gives nothing else
  loops(n)                       the game's loop, paused, n times
  read(name, want=, using=, **args)  a reading; with `want`, the script stops unless it shows it;
                                 `using`: readings of earlier steps, by their names, as arguments
  park()                         the pointer back to its place of rest (every script that points)
A key, a click and a pointing say what they need (`needs`): what decides where the input goes (the box a
crew key is counted by, the links a sector's key is counted by) and what the game asks before it takes it
(alive, ours, able to be ordered, powered, on the open map, the scrap there), each a place of the state and
what must stand there (need, needed). The game's side holds it in the whole state read right before the
input, with no loop between; where it is otherwise the script stops and the input is not given. What the
state does not collect of it (the drive's charge against its full, the box under the pointer) is a reading
in the script, right before the input. A need says what the game requires, never that something is
unchanged; and of what the bot is not given only what the screen shows elsewhere (the sector choice
open). The inputs of every operation and what each needs are pinned (tests/test_frame.py, NEEDS).
Right before a button (click, press, release) the game's selection of the last pointing is asked once more,
with no loop between: a key or a reading may stand between a pointing and its button.

What the pointer holds between a press and its release is a reading (`carries`): asked right after the
press, after every loop and right before every input up to the release, and the release says what it shows
then. A pointing in between whose loops change it says what it shows from then on. A script cannot end, park
the pointer or give any other input with the button down (Request.pressed); one that stops there is a fault
like any other, and its process plays no other run.

A step that takes away, moves or changes a thing the request names says so (`then=[leaves(field, change)]`
of an input, a pointing or loops(n)): what the things of its table are after it, a pure function of what they
were given as, written out before the first input (Request.becoming). Right after the step, with no loop
between, the whole state must show it, and from there on that is what every later input is held to; a later
step's `leaves` starts from it. So the thing may go in no other way, and an input that names it after it went
is held to what took its place. A row of the table that is no entry of the observation's (frame.OTHER) is held
to nothing but that it is there. After the last input nothing names the thing any more: the parking holds it
not, and a script whose last input takes it away need say so only to have it held.

Both can only end a request in a fault: what is carried and what becomes of a thing pick no outcome, no input
and no loop. A state that begins with the press and ends with the release is named by it (`begins`).

Which loops can change the things named at all: one that carries out an answered choice, and an arrival
(below; no script is under way then), and one that an input of the script brings about, which `then` names.
The loops of a script are the paused game's. A player's sequence that needs the game's own time to pass while
something is held is not built as a script: it is refused before any input, or it is two requests.

A key or a click may `watch` a reading: unchanged across the input means the game declined it, unless it reads
what was asked for (`asked`): then the game has taken the request, whether or not there was anything left to
change, and the script goes on as after any input taken. With `moves` ("up", "down", per field of it) a value
that went the other way stops the script there. In a script that points, a watched input that turns something
over says in `marks` which of those places one the game declines may change (none: []); the game's side holds it
to that before the pointer goes back, and Operation.marks says their values as for any other. Where the game
shows a decline only in a later loop (an event it queues), `shown` says in how many and by what reading: those
loops run whether the input was taken or declined, so a script that runs no loop after them takes the same time
either way, and a declined one that does not show it is a fault. (What else a script does with what it got, as
the closing of the screen, a declined request does not do: those loops are the paused game's, and no game time.)
What an operation adds on the game's side is a target or a reading, never a sequence; and for a thing it points
at, an entry of the list of what may be under the pointer (lua/targets.lua, under): no pointing starts with one
under the resting pointer. A click that is to reach nothing is given where the pointer rests, at the target
{"rest": button}: selected when the loop before the click found nothing of that list there, nor anything else the
list says a click of that button works (what is armed).

The reply to each input is held to the plan before anything else is given, and the move of the
pointer back to its rest is an input like any other: between a key or a click and the next step that
gives the game anything there is a wanted reading (or the input is watched; a pointing has the
game's own selection read back, and a parking turns over nothing of its own). A plan without it is
Misdeclared (Request.check). Where what the reply must show is known only once the script runs (the
points a beam's two clicks left), the reading is given the earlier ones (`using`) and holds them
itself. The proof of a decline is whole before the pointer goes back (`marks`, above).

Every input is given between two whole states, read right before and right after it with no loop
between, and every place where the two differ must be one the step declares the input turns over at
once (`turns=`: paths as `changes` writes them, "[*]" for any place of a list). A path names one
field and nothing under it: a cause names the fields it changes, never a part of the state they are
in. A field that comes or goes as a whole (".map.buttons" as the map opens) is named itself.
Anything else changed is a fault and stops the script. A move of the pointer is an input like the
others: what it turns over is the frame's own (POINTER), once.

The states compared are what the collector reads from the game's memory (lua/observe.lua): what a
player can see and the run's own state, the generator included. Files are outside it. An input
that makes the game save (a store tab queues game event 13 and the next loop writes the run's own
save folder, which no run loads) turns over nothing here: a save is not progress of the run
(ruled 2026-11-30).

What is predicted and what is not
---------------------------------
The frame has no expected state that an operation fills in, so none can be filled from the reply.
Three declarations say what a request expects of the game, and each is checked:
  outside `turns`   predicted, by the frame: equal across the input;
  inside `turns`    declared as not predicted: the place may change and nothing is said of its
                    value, unless the operation holds it by name;
  by name           `read(..., want=)` in the script, Hold after it: the value the operation states.
                    What an input's own reply shows is held in the script (above); a Hold is for what
                    only the state after it shows.
Across a loop nothing is predicted but what is held by name. The harness lists, per operation,
every place the stand-in game changes whose value no check notices (tests/test_frame.py,
NOT_PREDICTED), and fails when the list is not the pinned one: a part of the state that stops
being predicted shows there.

What each declaration is held to
--------------------------------
- A Plan is only returned after a Situation: what the bot is told it can do (`can`) and what the
  environment refuses for the situation are one rule, written once (visible.refusal).
- What the bot is given is said per field, not per thing. A field's condition stands beside its name
  in the mask (visible.py) and is one of: the thing is on the screen (a door's picture, its animation
  frame); a hover would show it (a door's setting, which the game shows as the pointer's door cursor:
  given exactly when the pointer could select the door). The second kind is never written twice: the
  mask and the operation that presses the thing call the same function (as `can` and a Situation
  share visible.refusal), so "it is shown" and "it could be selected" cannot drift apart. `names`
  (which handles a request may use) stays a third, separate declaration: a thing is in the list
  while it is on the screen, whether or not it can be selected now.
- The rule follows the inputs the script really uses: where each kind of input the script makes
  first (key, left, right) must go is held against where the observation says it goes, before the
  first input, and against the kinds the rule itself asks for (visible.USES: one place, or
  the several a kind of input may go to, each of them a `to` of the script's).
- "Given" and "possible" are two declarations. Every field of a request is declared: in `names` as a
  handle of something the bot must have been given, with its kind (visible.HANDLES), or in `plain` as
  no handle, with what it is. A field in neither is Misdeclared where the operation is registered
  (operation). Handles are resolved against the observation of the decision (resolve), never against
  the raw state; one that is not in it is NotShown, whatever its kind, so an operation is only ever
  asked about a thing that was given. Whatever a possible request needs in order to name its target
  must be visible; the converse need not hold (a thing can be read and not be pressable).
- What a handle stands for is the entry of the observation the bot read it from: the slot, and what the
  mask said is in it. Which fields of an entry say that is declared per kind (visible.TABLES: `what`,
  and `stands` for the rest, each with why it is not held), and they are held the same way for every
  kind: the decision's entry against the entry the observation would give now, at the request (locate:
  another one, or none, is NotShown, with no input), and then against the whole state read right before
  every key, button and pointing of the script (frame.lua, not_for_it: a fault, nothing given any more).
  Both are made from the entry alone (visible.held): a raw value the entry gives a projection of is held
  as that projection (whether a beacon was visited, not how often), and one it does not show (a label
  not yet read) is not held at all. One the entry shows only while something holds (visible.LABELLED, NAMED)
  is asked for by the same conditions in the raw state, the very ones the mask shows it by: a label that was
  shown and is not shown now differs, whatever the raw value beneath it. A condition is data (visible.condition:
  a path and a form, or all, any, none of such), read by one reader on each side (visible.holds; frame.lua, holds),
  so a new kind of thing is an entry of TABLES and HANDLES and no line of code of the frame's. So what comes
  of a request, and when the next decision comes, follow from what the bot was given and from what a player
  would see happen: for two states the bot is shown the same of, at the decision and at every loop, the
  request ends the same, with the same inputs and the same time (tests/test_alike.py, for every operation and
  every kind of handle), and a travel request that did not happen waits the same whether it was refused or not
  shown (runner.perform).
  For a crew member, that it lives and that it is ours are held with it. No operation carries an identity by
  itself. (At the script's start the state is the one the request was decided from, with neither a loop nor a
  picture between: there a difference is two readings of one state that disagree, which is the environment's
  fault and no word about what the bot was given.)
- The second layer is for a thing replaced by one that looks the same. A handle is a number in
  something (its container: a dialog, a ship, a map), and which one that is is a count of the bridge's
  that moves whenever the game replaces it: another dialog, another ship, another map, or the same one
  after an arrival, and the request is NotShown. So a decision answers a dialog once, and names nothing
  by a handle once it has jumped. A count may pick an outcome only because each of its moves comes with
  something a player sees (read from the binary):
    dialog     SetChoices, called by CommandGui::NewLocation alone, which opens the box (0x4fbc80);
               GetChoice, which takes what the dialog's key or click chose and closes it (0x4e5e18)
    location   CreateLocation, from CheckForNewLocation alone in play (0x63575b; LoadEvent is the
               console's, CreateNewGame and LoadGame a run's start): an arrival, or the end of a wait
    map        GenerateMap, from CheckForNewLocation alone in play (0x6357b8): the next sector
    enemy      ShipManager's constructor, from CreateLocation and from an answered dialog (UpdateLocation
               0x633908): a ship appears; ClearLocation takes it: there is none
    player     the run's start alone (with the location)
    crew       the same as the player ship's: whose crew it is. Who is in it, the entries say
  The game lists a crew member with the ship it stands on (ShipManager::AddCrewMember 0x4bcaf0, as a teleport
  arrives: CompleteShip::OnLoop 0x4211eb), so ours aboard the enemy ship is a row of the enemy's list. It is a
  thing of the same table all the same (visible.CREW_LISTS): a table's rows may stand in several lists, a handle
  is the number its entries give it (Table.entries) and no place of a list, and what an operation is handed is the
  row's path in the state (visible.Row), to be looked up by visible.at.
  A crew member moves up the list as one ahead of it goes, and is found again by what was shown of it: by
  its look (Table.look), where it was the only one of the look and is so now, and the operation is handed
  its place; where nothing given looks so (off the list, dead, another's: the mask shows the three the same)
  the request is refused ("gone"). Of two that look the same, then or now, no look says which is which: the
  entry under the handle is the one, if it is the very entry that was given (but for what the decision's
  requests select), else the request is NotShown. The member's own number (`number`) finds
  nothing and holds nothing: one named P that moved up beside a P who left, with another of the same look in
  P's place, are one and the same observation, so a number that tells them apart would tell the bot what it
  was not shown. A weapon's number likewise: two alike changed over (SwapArmaments) show nothing, so what our
  weapons, drones and equipment boxes are entries of (the container "gear") is the rows of them with which thing is in
  each place, and one of them named in an observation of other rows is NotShown, as is one where another thing is
  anywhere among those shown (Table.together): the whole gear is refused, not the entry that moved, so a weapon that
  stands where it stood is NotShown too once any two others were changed over. The slot's key is else the player's, for
  what is in the slot.
  Every other thing must be where it was. The same number told of two is still a failed reading where the state is
  received (shape.py). They are the bridge's own counts (vbridge.cpp, "things"; main.lua, containers), never an
  address: a new object can have an old one's. What a table's handles are numbers in (its container) is an entry
  of the list main.lua keeps of them, with what makes it another, and a word of shape.CONTAINERS: a new kind of
  thing is in one of those there, or adds its own in those two places. The collector tells them beside the state
  (lua/observe.lua, "aside"; FTLEnv.aside), and they are no part of the state that is recorded, masked
  or held against a golden run. But for a member's: it has one number, the fight record's (vbridge.cpp,
  Member), which is in the state as `number`, recorded, since the record's lines say by it which member they
  are of; and in no mask (tests/test_alike.py: whatever it is, the request ends the same).
- A crew member on no ship (on_ship -1) is a state of the game: killed and not yet off the list, or in
  transit. The dead are not in the observation and no handle is theirs. A living one is given with `ship` -1,
  and ordered nowhere: no room is one it could be sent to, so an order of it is NotShown (resolve). The ship a
  member is shown on and the ship its rooms are looked up on are one value (visible._stands_on).
- `refuses` and `holds` list every reason and every hold the operation may yield. The harness
  (tests/test_frame.py) fails for one that no pinned case exercises, and for a pinned case whose
  outcome does not change when a check is knocked out.
- An input that opens or closes a window is navigation, and navigation is not free of effects in
  this game (a closing tab applies what is pending and makes the game save). So it goes by a
  declared route (`opens=` names an entry of visible.ROUTES): the route says once what it may
  disturb and which situation rule is its precondition, and a request that takes it must have
  asked that rule. The bot's "this can be brought onto the screen" is the same rule. (That a route
  reaching the game's save would complete a pending arrival needs no word of its own: no input is
  given while one is pending.)
- Some states no decision is taken in and no run starts in (the tutorial, the options window, the
  menu, a crew name being edited, an item of equipment held by the pointer, a purchase on the upgrade
  screen not yet applied). They are listed in one place with the game's flag for each
  (lua/observe.lua, "impossible", told beside the state as the identities are), and any of them is a
  fault before any input, for every request and at every decision (decidable), and before and after
  every input of a script (frame.lua, unfit). The one exception is a state an input of the running
  script says it `begins` (a press that takes hold of something, a purchase until the screen's
  close): it is that script's own until the game shows it ended, and a fault where the script ends in
  it. No operation plans for any other.
- `result` says which of two things a request is. SEEN: the request names a player's input (a
  click that toggles, a key, an order) and the game fixes what comes of it; the result says what a
  player then sees, and nothing is promised about a state. HELD: the request is held to an end
  state it states, which the observation can confirm; a wanted reading after its last input or a
  Hold after the script holds it. A request must not name a target state the screen cannot confirm.
- A pointer move is an input: the boundary "before the first input" is before the first key, the
  first button and the first move of the pointer. Whatever decides where the pointer goes, and
  whether the point is free, is read before it.
- A whole state is never compared across a loop. Every input, and a declined one too, is held
  against the state read right before it with no loop between, so no operation predicts what a
  paused loop does.
  What a paused loop is known to change (read from the binary and shown on the game: it runs for
  our ship only, WorldManager::PauseLoop; SystemControl::OnLoop clears the reactor's mark of a
  declined power key and the system boxes' key marks decay; the combat control updates the enemy's
  display boxes) is why. An operation that has to hold a state across loops names the fields it
  waits on (`read(..., want=)`, a Hold) and nothing else.
  A paused loop can also close up our crew list (UpdateCrewmembers 0x4c8d8b takes the dead off it, 0x4c66de):
  it carries out an answered choice (0x41bf10 -> UpdateLocation -> CheckStatusEffects 0x6333df -> our ship's
  OnLoop 0x630339), and an arrival (CheckForNewLocation -> CreateLocation -> CheckStatusEffects 0x632d2b).
  A loop that does neither does not touch the list (ShipManager::PauseLoop and Ship::PauseLoop touch no
  crew). So the list of a script that names a member does not move: only `choose` answers a choice, names an
  option alone and holds nothing of the crew; and no input is given with an arrival pending (unfit). (A drone
  powered up compacts it too, 0x4c7933: from the drone's own key and box, DroneControl::SelectArmament
  0x5129b3, which no operation gives, and from a load of a save.) Were it to move, the held entries say so.
- What a decline proves is fixed at the input the game declined (the whole states right before and
  right after it). What its answer lists as changed is everything the request changed, the parking of
  the pointer included.
- A state and a reply are held to their form where they are received (shape.py, FTLEnv): the fields,
  their types, and every place in a list within it; that the state is of the sections asked for, and that
  a ship or a dialog that is not in it is one the bridge says is not there (shape.asked, `aside`); the
  answer to a script alike, with what each of its steps must have answered, where it ended and why
  (shape.answer_fault), and the two states a decline is proved by (decline), which are held to all a state
  received at the top is and compared whole. A broken reply is a failed reading: never a state, a success
  or a decline. What the environment's own code then trips over is its own mistake.
- Nothing recorded depends on the order of a table: results and messages are built here, from
  named fields, never from a reply printed as it came.
"""

import copy
import json
import re
from dataclasses import MISSING, dataclass
from dataclasses import fields as dataclass_fields
from types import UnionType
from typing import ClassVar

from . import shape, visible
from .game import GameError
from .shape import SECTIONS


class ActionError(RuntimeError):
    """The request was refused (the game itself is still fine). `reason` says why in one word, and is all the bot
    is given of it. The text and `turned` (a decline's: the places in the raw state its inputs changed, which the
    bot is not shown) are for the run's record and the tools (runner.perform, evidence)."""

    def __init__(self, message, reason=None, turned=None):
        super().__init__(message)
        self.reason = reason
        self.turned = turned


class ReadingFailed(GameError):
    """A state came back without something it should carry (a collector reported an error, or the
    reply had no state). Every state passes through FTLEnv._take, so every failed reading is one of
    these: counted as an environment fault, never replaced by a default."""


def parts(told):
    """A state as a reply carried it -> (the state, what the collector told beside it). What is told beside
    (lua/observe.lua, "aside": what holds the things the bot's handles name, the states no operation
    produces) is no part of the state anyone records, masks or decides on. A state with a part that could
    not be read is a failed reading, whatever its `errors` look like."""
    if not isinstance(told, dict):
        raise ReadingFailed(f"the state is no object: {told!r:.80}")
    if "errors" in told:
        errors = told["errors"]
        raise ReadingFailed(
            "collector errors: " + ("; ".join(map(str, errors)) if isinstance(errors, list) else f"{errors!r:.80}")
        )
    return {name: value for name, value in told.items() if name != "aside"}, told.get("aside")


def unlike(raw, aside, sections, playing):
    """How a state and what was told beside it are not what the bridge gives to whoever asked for `sections`
    (None: the whole state) while a run is under way (`playing`), or None. Asked of every state received:
    a reply's own (FTLEnv._take) and the two a decline is proved by (Request.decline)."""
    found = shape.fault(raw, aside) or shape.asked(raw, aside, sections, playing)
    if found is None and raw["started"] and "dialog" not in aside:
        found = ".aside.dialog is missing"
    return found


class Misdeclared(GameError):
    """An operation's declaration breaks the frame's rules (a plan without a situation, a check or
    an advance it did not declare, a watched input with no state to hold it against). The
    environment's fault, found by the harness before any run."""


class NotShown(ValueError):
    """A request named something by a handle the bot was not given at this decision. No input
    reaches the game."""


class Malformed(ValueError):
    """What was asked is not a request (make): the caller's error. Nothing reaches the game."""


# A state or a reading as an operation is given it. Asked for a field or a place it does not hold it is
# a failed reading, raised here: what is tripped over anywhere else in an operation is its own error.
# `get` and `in` ask whether a field is there (LEFT_OUT says which may not be).


def given(value, path):
    if isinstance(value, dict):
        return Given(value, path)
    if isinstance(value, list):
        return GivenList(value, path)
    return value


class Given(dict):
    """`unseen`: the fields of the sections an operation did not say it sees (`sees`, a plan's
    `sections`, an advance's). Asking for one is Misdeclared, whether or not the state at hand happens
    to hold the section: a field left out then means one thing only, that the collector read the
    section and found nothing there."""

    def __init__(self, value, path, unseen=None):
        super().__init__(value)
        self.path, self.unseen = path, unseen or {}

    def _asked(self, name):
        if name in self.unseen:
            raise Misdeclared(f"{self.path}: {name!r} is read without the section {self.unseen[name]}")

    def __getitem__(self, name):
        self._asked(name)
        if not super().__contains__(name):
            raise ReadingFailed(f"{self.path} lacks {name!r}")
        return given(super().__getitem__(name), f"{self.path}.{name}")

    def get(self, name, default=None):
        if name not in self:
            return default
        return self[name]

    def __contains__(self, name):
        self._asked(name)
        return super().__contains__(name)

    def items(self):
        return [(name, self[name]) for name in self]

    def values(self):
        return [self[name] for name in self]


class GivenList(list):
    def __init__(self, value, path):
        super().__init__(value)
        self.path = path

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[place] for place in range(*index.indices(len(self)))]
        if type(index) is not int or not 0 <= index < len(
            self
        ):  # counted from the end by none: a place below 0 is no place of a list
            raise ReadingFailed(f"{self.path} has no place {index}")
        return given(super().__getitem__(index), f"{self.path}[{index}]")

    def __iter__(self):
        return (self[index] for index in range(len(self)))


def seen(raw, sections, kind):
    """The state `raw` as the operation `kind` is given it: of `sections` (None: all of it)."""
    sections = tuple(SECTIONS) if sections is None else sections
    unseen = {name: section for section, names in SECTIONS.items() if section not in sections for name in names}
    return Given(raw, f"{kind}: the state", unseen)


# The fields the collector leaves out of a state to say that the thing is not there (each with what
# its absence says). Every other field a request reads must be in the state: without it the request
# is a fault, never refused and never planned otherwise (tests/test_frame.py takes each field away
# in turn). A part the collector tried to read and could not is not left out silently either: it is
# named in the state's `errors`, a fault before any request is decided (FTLEnv._take).
LEFT_OUT = {
    ".enemy": "no ship is at the beacon with ours",
    ".event": "no event dialog is open (CommandGui::choiceBoxOpen)",
    ".equipment.boxes[*].holds": "the box is empty",
    ".last_arrival": "no jump of this run has arrived yet (the bridge's own count, lua/main.lua)",
    ".map.here": "the ship is between sectors: no current beacon while the sector jump runs (StarMap::currentLoc)",
    ".player.crew[*].ability": "the member has no ability of its own to use (observe.lua, ability_of)",
    ".enemy.crew[*].ability": "the same",
    ".player.crew[*].attacked_door": "the member breaks no door down (observe.lua, attacked_door)",
    ".enemy.crew[*].attacked_door": "the same",
    ".player.rooms[*].system": "the room holds no system (observe.lua, rooms_of)",
    ".player.systems[*].upgrade_cost": "the system's box shows no price: it is at its top level",
    ".player.reactor.upgrade_cost": "the reactor has all its bars",
    ".player.systems[*].upgrade_pending": "no purchase of the system waits to be applied",
    ".player.reactor.upgrade_pending": "no purchase of a bar waits to be applied",
}


# ---- what request(), after() and declined() yield and return ----


@dataclass(frozen=True)
class Refuse:
    reason: str
    why: object  # a text: refused; anything false: the check passed


@dataclass(frozen=True)
class Gate:
    """The game's own reading of what a situation rule says, held against the rule. Where the rule
    lets the request through, the reading rides in the script as its first step and must show
    `want`. Where the rule refuses and `problem` is given, the reading is asked for by itself and
    `problem(why, value)` is a text when the two disagree (a fault, before the refusal). `when(raw)`:
    whether the game's reading speaks of this state at all (default: always)."""

    reading: str
    want: dict
    when: object = None
    problem: object = None


@dataclass(frozen=True)
class Situation:
    rule: object  # a name of visible.ACTIONS, "upgrade", or a function raw -> why
    gate: Gate | None = None


@dataclass(frozen=True)
class Hold:
    name: str
    problem: object  # a text: a fault; anything false: it holds


class Read:
    def __init__(self, name, **args):
        self.name, self.args = name, args


@dataclass(frozen=True)
class Advance:
    """Game time the request exists to let pass, in steps of `chunk` frames until `until(raw)`
    holds (and the ship no longer jumps, unless the game interrupted the step). A game over on the
    way is an outcome, any other interruption before `until` holds a fault, and so is `max_frames`
    without it. The stop rule and the cap are the frame's (Request.advance): no more than
    `max_frames` frames are run, whatever the step, those in which a step goes on over a pending
    arrival included (main.lua)."""

    what: str
    until: object
    max_frames: int = 1800
    chunk: int = 60
    sections: tuple = ("map", "event")  # of the state each step's answer carries


@dataclass(frozen=True)
class Passing:
    """Returned by request() of an operation whose `time` is ASKED: the request is game time and nothing
    else. `frames` of it in all, in steps of `chunk`, until look(before, after, kept) says why to stop
    (Look). `before` and `after` are the masked observations (visible.mask) at the two ends of the step and
    the rule is given nothing else: no raw state, no word of the bridge's. `kept` is what the last look of
    this run left, None when game time has passed otherwise since (or none has). stands(observation): why
    game time does not pass there, None where it does; the bridge's own word is held to it. late(before,
    after, extra_frames): whether an arrival was made between the two, the one reason a step exceeds the frames
    it was asked for (main.lua, progress); a longer step without it is a reading that failed. And where the
    run goes on, no step ends with an arrival still pending (decidable). It counts game time in frames, so
    asked under a clock that is not fixed it is misdeclared."""

    what: str
    frames: int
    chunk: int
    look: object
    stands: object
    late: object


@dataclass(frozen=True)
class Look:
    """What a Passing's rule says of one step: why to stop there (None: go on), the names of what it saw
    in it, and what it keeps for the next look."""

    stopped: str | None
    changes: tuple = ()
    kept: object = None


@dataclass(frozen=True)
class Done:
    value: object = None


@dataclass(frozen=True)
class Refusal:
    """What declined() returns when the game declined the request: refused, after the proof. turned: the frame's
    (Request.decline)."""

    reason: str
    message: str
    turned: tuple = ()


@dataclass
class Plan:
    steps: list
    sections: object = None  # the sections of the state the answer carries (None: the whole state)
    advances: tuple = ()  # every Advance after() may yield
    order_ship: str | None = None  # the ship whose drawn destination marks answer the watched click


# ---- the steps ----


def _step(do, called, fields):
    step = {"do": do, **{name: value for name, value in fields.items() if value is not None}}
    if called is not None:
        step["_as"] = called  # the name its reading is asked for by (Got)
    return step


def shows(reading, want, *, loops=1, **args):
    """How the game shows that it declined an input, `loops` loops after it (`shown=` of a watched input)."""
    return {"name": reading, "want": want, "loops": loops, **({"args": args} if args else {})}


def _watch(watch):
    return None if watch is None else {"name": watch[0], "args": watch[1]}


# What a move of the pointer may turn over at once, wherever it goes: each place by name, with why.
# Nothing else is left out of the comparison across a pointing or a parking (what is under the
# pointer is decided in the game's next loop, and the hover it sets is the loop's, not the move's:
# none of 1,200 pointings and parkings on the game changed any other place).
POINTER = {
    ".player.power_marks.boxes[*].key_pressed": (
        "SystemBox::MouseMove fades the mark a power key left on a system's box (0x57d737-0x57d7b7); "
        "seen on the game across 8 of 410 trips through the ship screens' tabs (gear lane, 2026-11-30)"
    ),
}


def _begins(names):
    return list(names) if names else None


def _declines(moves, marks, shown, asked):
    return {"moves": moves, "marks": None if marks is None else list(marks), "shown": shown, "asked": asked}


def need(path, lacks=(), shown_as=None, **fields):
    """One thing an input needs of the state right before it, with no loop between (`needs`): at a path of
    the state ("": the state itself) these fields with these values. lacks: fields that are not there;
    shown_as: field -> ">n" for one that must be above n (its value here says whether it must)."""
    item = {"path": path, "want": fields, "lacks": list(lacks)}
    return item if shown_as is None else {**item, "as": dict(shown_as)}


def needed(path, value):
    """The same of a whole value (a list, a number): it must be this one."""
    return {"path": path, "want": value}


# What becomes of a table's things (`leaves`): pure functions from the rows of the table (what each thing is,
# Table.what; OTHER for a row the bot is given no entry of) and the places of those named to the rows there
# must be then. A row the same as before says that it stays.
OTHER = "a row that is no entry of the observation's"  # held to nothing but that it is there


def closed_up(rows, place):
    """The one named is gone, and those after it have moved up."""
    return [*rows[:place], *rows[place + 1 :]]


def swapped(rows, place, other):
    """The two named have changed places."""
    out = list(rows)
    out[place], out[other] = rows[other], rows[place]
    return out


def traded(*fields):
    """The two named stay and have changed these fields over."""

    def change(rows, place, other):
        out, one, two = list(rows), rows[place], rows[other]
        out[place] = {**one, **{name: two[name] for name in fields}}
        out[other] = {**two, **{name: one[name] for name in fields}}
        return out

    return change


def lost(*fields):
    """The one named stays and has these fields no more."""
    return lambda rows, place: [{**row, **dict.fromkeys(fields)} if at == place else row for at, row in enumerate(rows)]


@dataclass(frozen=True)
class Leaves:
    field: str
    change: object
    others: tuple


def leaves(field, change, *others):
    """What a step makes of the thing a field of the request names (`then=` of the step): from the step on
    the things of its table are held to what `change` makes of them (above), all of them: change(rows, the
    place of the thing, the places of the things of the same table that `others`, fields too, name)."""
    return Leaves(field, change, others)


def carries(reading, want, **args):
    """What the game must say the pointer holds (a reading and what it shows)."""
    return {"name": reading, "want": want, **({"args": args} if args else {})}


def _then(step, then):
    if then:
        step["_then"] = tuple(then)
    return step


def key(
    hotkey=None,
    *,
    code=None,
    to="ship",
    needs=(),
    turns=(),
    watch=None,
    moves=None,
    marks=None,
    shown=None,
    asked=None,
    begins=(),
    opens=None,
    then=(),
    name=None,
):
    """The key the game binds to `hotkey`, or the fixed key `code`. needs: what decides where it goes and
    whether the game takes it, as the state right before it must show it (need). turns: what the key turns over
    at once. moves: fields of the watched reading -> the way they may go ("up", "down"). marks: of `turns`, what a
    declined one may have changed. shown: how the game shows a decline later (shows). asked: what the watched
    reading reads where what was asked for stands, changed or not: the input is then not declined. begins: the
    states of "impossible" this input begins (its own from here to their end). opens: the window this
    key opens or closes (navigation: inputs after it go elsewhere)."""
    fields = {"hotkey": hotkey, "code": code, "to": to, "turns": list(turns), "watch": _watch(watch)}
    step = _step(
        "key",
        name,
        {**fields, **_declines(moves, marks, shown, asked), "needs": _needs(needs), "begins": _begins(begins)},
    )
    if opens is not None:
        step["_opens"] = opens
    return _then(step, then)


def _needs(needs):
    return list(needs) if needs else None


def point(at, *, loops, to="ship", parked=True, needs=(), turns=(), carries=None, then=(), name=None, **extra):
    """carries: between a press and its release, what its loops make of what is carried, where they change it.
    then: what its loops make of the things named (leaves)."""
    fields = {"at": at, "loops": loops, "to": to, "parked": None if parked else False, "needs": _needs(needs), **extra}
    return _then(_step("point", name, {**fields, "carries": carries, "turns": [*POINTER, *turns]}), then)


def click(
    button="left",
    *,
    to="ship",
    autofire=None,
    needs=(),
    turns=(),
    watch=None,
    moves=None,
    marks=None,
    shown=None,
    asked=None,
    begins=(),
    opens=None,
    then=(),
    name=None,
):
    fields = {"button": button, "to": to, "autofire": autofire, "turns": list(turns), "watch": _watch(watch)}
    step = _step(
        "click",
        name,
        {**fields, **_declines(moves, marks, shown, asked), "needs": _needs(needs), "begins": _begins(begins)},
    )
    if opens is not None:
        step["_opens"] = opens
    return _then(step, then)


def press(*, carries, to="ship", needs=(), turns=(), begins=(), then=()):
    """The left button down at the point last pointed at, up to its release. carries: what the game must say
    is held then (carries), right after the press and right before every input up to the release."""
    fields = {"to": to, "carries": carries, "turns": list(turns), "needs": _needs(needs), "begins": _begins(begins)}
    return _then(_step("press", None, fields), then)


def release(*, carries, to="ship", needs=(), turns=(), begins=(), then=()):
    """The button up at the point last pointed at. carries: what the game must say is held right after it."""
    fields = {"to": to, "carries": carries, "turns": list(turns), "needs": _needs(needs), "begins": _begins(begins)}
    return _then(_step("release", None, fields), then)


def loops(n, *, then=()):
    return _then({"do": "loops", "n": n}, then)


def read(reading, *, want=None, ends=False, name=None, using=None, **args):
    """using: names of the reading's arguments -> names of earlier steps that read something."""
    step = _step("read", name, {"name": reading, "args": args or None, "want": want, "ends": ends or None})
    if using is not None:
        step["_using"] = using
    return step


def told(steps):
    """The script as the game's side is given it: the frame's own fields left out, and the earlier
    readings a step uses named by the numbers of their steps."""
    numbers = {step["_as"]: number for number, step in enumerate(steps, 1) if "_as" in step}
    out = []
    for step in steps:
        sent = {name: value for name, value in step.items() if not name.startswith("_")}
        if "_using" in step:
            sent["using"] = {arg: numbers[name] for arg, name in step["_using"].items()}
        out.append(sent)
    return out


def park(*, picture=False):
    """Return the pointer to rest. With picture, end the script after one paused loop there, also on a decline."""
    return {"do": "park", "turns": list(POINTER), **({"picture": True} if picture else {})}


INPUTS = (
    "key",
    "click",
    "press",
    "release",
)  # the steps that give the game a key or a button (a decline counts those before it)
GIVEN = shape.GIVEN  # and those that move the pointer: every step that gives the game anything
SEEN, HELD = "seen", "held"  # what a request's result is (the module text)
ON_THE_WAY, ASKED = "on the way", "asked"  # how game time passes with a request (Operation.time)


def planned_loops(steps):
    """The loops the first `steps` run: the plan's own count."""
    return sum(
        step.get("n", 0)
        if step["do"] == "loops"
        else step.get("loops", 0) + step.get("shown", {}).get("loops", 0) + int(step.get("picture", False))
        for step in steps
    )


def entry_routes(steps):
    """Where the script needs each kind of input to go when it starts: for a key (other than
    Escape, which the game handles ahead of its windows), the left button (a pointing counts: the
    game decides what is under the pointer on the left button's path) and the right button, the
    `to` of its first use, up to and including the first input that opens or closes a window."""
    routes = {}
    for step in steps:
        kind = None
        if step["do"] == "key" and step.get("code") != 27:
            kind = "keys"
        elif step["do"] == "point" or (step["do"] == "click" and step["button"] == "left"):
            kind = "clicks"
        elif step["do"] == "click":
            kind = "rclicks"
        if kind:
            routes.setdefault(kind, step["to"] if isinstance(step["to"], list) else [step["to"]])
        if "_opens" in step:
            break
    return routes


def changes(before, after, path=""):
    """The places where two states differ ([] when equal), as paths like ".player.systems[2].power"."""
    if isinstance(before, dict) and isinstance(after, dict):
        out = []
        for name in sorted(set(before) | set(after), key=str):
            out += (
                changes(before.get(name), after.get(name), f"{path}.{name}")
                if name in before and name in after
                else [f"{path}.{name}"]
            )
        return out
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return [
            place for i, (x, y) in enumerate(zip(before, after, strict=True)) for place in changes(x, y, f"{path}[{i}]")
        ]
    return [] if before == after else [path or "."]


# ---- an operation ----


def read_from(table):
    """The sections of the state a table is read from: those that bring the fields its rows' paths begin with.
    A field that every state has is of none of them, and is read whatever was asked for."""
    out = set()
    for rows in table.lists:
        field = re.match(r"\.(\w+)", rows)
        found = [section for section, names in SECTIONS.items() if field and field[1] in names]
        if not found and not (field and field[1] in shape.EVERY):
            raise Misdeclared(f"a table is read from {rows}, which no section brings and not every state has (shape)")
        out.update(found)
    return out


for _table in visible.TABLES.values():
    read_from(_table)

ABSENT = object()  # the default of a field a request may leave out, where leaving it out is told apart
OPERATIONS = {}  # a request's type -> its operation


def operation(cls):
    """Register an operation under its `kind`, the type a request names it by. Every field of its request
    is declared as a handle (`names`) or as none (`plain`), and nothing else is."""
    if cls.result not in (SEEN, HELD):
        raise Misdeclared(f"{cls.kind} does not say what its result is")
    fields = {spec.name for spec in dataclass_fields(cls) if spec.init}
    for name in sorted(fields ^ {*cls.names, *cls.plain}) + sorted({*cls.names} & {*cls.plain}):
        raise Misdeclared(f"{cls.kind}: {name} is not declared as a handle or as none, or is no field, or is both")
    for name, declared in cls.names.items():
        kind, beside = declared if isinstance(declared, tuple) else (declared, None)
        target = visible.HANDLES.get(kind)
        if target is None:
            raise Misdeclared(f"{cls.kind}: {name} is a handle of no known kind: {kind!r}")
        if isinstance(target, tuple) != (beside is not None) or (beside and cls.names.get(beside) != target[0]):
            raise Misdeclared(f"{cls.kind}: {name} is a {kind}: say of what (the field that names it), and of no other")
        tables = target[1].values() if beside else (target,)
        for section in sorted({section for table in tables for section in read_from(visible.TABLES[table])}):
            if cls.sees is not None and section not in cls.sees:
                raise Misdeclared(f"{cls.kind}: {name} is a {kind}, read from the section {section} it does not see")
    OPERATIONS[cls.kind] = cls
    return cls


class Operation:
    """One thing a player can do, as a declaration. A dataclass: its fields are the request's
    fields, each with the type the request must give it (a field without a default must be there)."""

    kind = None  # the request's type
    result = None  # SEEN (the game fixes what an input does) or HELD (an end state the observation confirms)
    sees = None  # the sections a state read anew for the request holds (None: the whole state)
    # field -> the kind of handle it is (visible.HANDLES), resolved before the request; for a number of the
    # ship another field's thing stands in, the kind and that field
    names: ClassVar[dict] = {}
    plain: ClassVar[dict] = {}  # every other field -> what it is
    refuses = ()  # every reason request() may refuse with
    holds = ()  # every name request(), after() and declined() may hold
    declined_as = None  # the reason of a decline, for an operation that watches an input
    # How game time passes with the request: None, it does not; ON_THE_WAY, its result waits on some (a
    # Plan's advances); ASKED, it is game time and nothing else (a Passing). Asked of the operation made.
    time = None

    def request(self, raw):
        raise NotImplementedError

    def after(self, _raw, _got):  # the default: nothing to hold, no result
        return None
        yield

    def marks(self, before, _after):  # the default: a declined input writes nothing
        """`before` with what the game writes for a declined input taken from `after`."""
        return before

    def declined(self, _inputs, _raw, _got):  # an operation that watches an input writes its own
        """After the proof that a watched input changed nothing: Refusal or Done. `inputs`: how many
        keys and buttons of the script the game had taken before it."""
        raise Misdeclared(f"{self.kind} watches an input and does not say what a decline is")
        yield


def _fits(value, kind):
    """Whether a request's field is of the type its operation declares (True is no number)."""
    if isinstance(kind, UnionType):
        return any(_fits(value, one) for one in kind.__args__)
    return kind is object or type(value) is kind


def make(action):
    """The operation a request (a dict with "type") asks for. The one place a request is held to its
    form: what is not one is Malformed. (Raw inputs, mouse, click, key, and the environment's own
    readings are no type of a bot's.)"""
    if not isinstance(action, dict) or not isinstance(action.get("type"), str):
        raise Malformed(f"a request is a dict with a type: {action!r:.200}")
    cls = OPERATIONS.get(action["type"])
    if cls is None:
        raise Malformed(f"no action {action['type']!r}")
    fields = {spec.name: spec for spec in dataclass_fields(cls) if spec.init}
    unknown = sorted(str(name) for name in action if name != "type" and name not in fields)
    missing = [name for name, spec in fields.items() if spec.default is MISSING and name not in action]
    if unknown or missing:
        raise Malformed(
            f"{cls.kind}: "
            + "; ".join([f"no field {name}" for name in unknown] + [f"the field {name} is missing" for name in missing])
        )
    for name, spec in fields.items():
        if name in action and not _fits(action[name], spec.type):
            raise Malformed(f"{cls.kind}: {name} is {action[name]!r}, not of the type {spec.type}")
    return cls(**{name: value for name, value in action.items() if name != "type"})


@dataclass(frozen=True)
class Named:
    """What a field of a request names by a handle, as it stood at the decision: the handle, its table
    (visible.TABLES), which one its container was (`mark`), what it stood for, and where the handle is a
    place in the order of them all (Table.together) or the things move (Table.look) what every handle of
    the table stood for."""

    kind: str
    handle: int
    table: str
    mark: object
    thing: visible.Thing
    beside: tuple = ()


def resolve(shown, op):
    """Every field of a request that its operation declares as a handle (`names`) becomes what the
    handle stood for at this decision (`shown`: visible.handles of the decision's state). The one place
    a handle is resolved. A handle that was not given is NotShown."""
    written = {name: getattr(op, name) for name in op.names}
    for name, declared in op.names.items():
        handle = written[name]
        if handle is None:  # a field that may name nothing
            continue
        kind, beside = declared if isinstance(declared, tuple) else (declared, None)
        table = visible.HANDLES[kind]
        if beside is not None:  # a number of the ship the thing named by that field stands in
            owner, tables = table
            at = shown.thing(owner, written[beside])
            if at is None:
                raise NotShown(f"{op.kind}: no such {owner}: {written[beside]}")
            ship = visible.STANDS.get(at.what["ship"])
            if ship is None:  # it was shown on no ship: no room was given as one it could be sent to
                raise NotShown(f"{op.kind}: the {owner} {written[beside]} is on no ship, and names no {kind}")
            table = tables[ship]
        thing = shown.thing(table, handle)
        if thing is None:
            raise NotShown(f"{op.kind}: no such {kind}: {handle}")
        spec = visible.TABLES[table]
        all_of_it = tuple(shown.things(table)) if spec.together or spec.look else ()
        setattr(op, name, Named(kind, handle, table, shown.containers[spec.container], thing, all_of_it))


class Got:
    """What the script's named steps read: got["name"] (a watched input: {"before", "after"})."""

    def __init__(self, steps, readings):
        named = {index + 1: step["_as"] for index, step in enumerate(steps) if "_as" in step}
        self.values = {
            named[item["step"]]: item["value"] for item in readings if item["step"] in named and "value" in item
        }

    def __getitem__(self, name):
        if name not in self.values:
            raise ReadingFailed(f"the answer carries no reading of the step {name!r}")
        return self.values[name]

    def __contains__(self, name):
        return name in self.values


def situation(raw, rule):
    """Why the situation does not let a player make the request now, or None (one rule with the
    bot's `can`). A state that does not say is a failed reading."""
    try:
        if callable(rule):
            return rule(raw)
        return visible.upgrade_block(raw) if rule == "upgrade" else visible.refusal(raw, rule)
    except visible.ObservationError as error:
        name = getattr(rule, "__name__", rule)
        raise ReadingFailed(f"the situation for {name} could not be read: {error}") from error


def decidable(raw, aside, who):
    """Whether a decision may be taken, or a request met, in a state (`aside`: what the collector told
    beside it): asked by the runner of every state the bot is given and by the frame of every state a
    request is decided from, before anything else is asked of it. Not in a state no operation brings
    about and no run starts in (lua/observe.lua, "impossible"), nor with an arrival pending and the
    ship not jumping, nor in the one loop in which the game has opened the crew screen for a crew over full
    and not yet the ship screens around it (CommandGui::OnLoop 0x4ff013-0x4ff02c; the loop after has both):
    there the screen shows no window, game time stands, and what points at the ship selects nothing. No
    operation ends in that loop (a choice that gives the ninth member runs three, and no Escape is sent while
    the crew is over full: visible.OVER_FULL); a tool's raw Escape makes it. Each is the environment's fault,
    never a refusal."""
    aside = aside if isinstance(aside, dict) else {}
    found, arrival = aside.get("impossible"), aside.get("arrival")
    if not isinstance(found, list) or not isinstance(arrival, bool):
        raise ReadingFailed(f"{who}: the state does not say whether it is one a decision may be taken in")
    if found:
        raise GameError(f"{who}: the game is in a state no operation produces: {', '.join(found)}")
    if arrival and not raw.get("jumping"):
        raise GameError(f"{who}: an arrival is pending and the ship is not jumping: no decision is taken here")
    windows = raw.get("windows") or ()
    if "crew" in windows and "ship" not in windows and "choice" not in windows:
        raise GameError(f"{who}: the crew screen is opening (its window alone): no decision is taken here")


class Request:
    """One request on its way through the frame."""

    def __init__(self, env, op, without=frozenset(), evidence=None):
        self.evidence = evidence
        self.env, self.op = env, op
        self.without = without  # the harness's: checks knocked out, to show that each one counts
        self.seen = []  # the id of every check met, in order
        self.rules = []  # the situations asked
        self.gates = []  # the game's own readings of them, to ride in the script
        self.held = []  # what the raw state must go on showing for the things named to be the ones given
        self.now = None  # what the handles stand for in the state the request is decided from
        self.places = {}  # a field -> the table and the raw row of the thing it names
        self.marks, self.things = {}, {}  # the containers held, and what is held of each table
        self.counts = {}

    def perform(self, shown=None):
        """shown: what the bot was given at the decision (visible.handles); None: the decision is now.
        -> the request's result; ActionError when refused or declined; NotShown; GameError on a fault."""
        op, env = self.op, self.env
        try:
            if shown is not None:
                resolve(shown, op)
            raw = env.current(None if op.sees is None else list(op.sees))
            decidable(raw, env.aside, op.kind)
            if shown is None:
                resolve(visible.handles(raw, env.aside), op)
            self.locate(raw)
        except visible.ObservationError as error:
            raise ReadingFailed(f"{op.kind}: what the handles stand for could not be read: {error}") from error
        outcome = self.decide(seen(raw, op.sees, op.kind))
        if isinstance(outcome, Plan):
            outcome.steps = [*self.gates, *outcome.steps]
            self.check(raw, outcome)
            if outcome.order_ship:
                self.masked(raw)  # Require a readable observation before sending the first input.
                self.start_picture = {key: raw[outcome.order_ship][key] for key in ("drawn", "destinations")}
            return self.run(outcome)
        if isinstance(outcome, Passing):
            return self.passage(outcome)
        if not isinstance(outcome, Done):
            raise Misdeclared(f"{op.kind}: request() returned {outcome!r}")
        return outcome.value

    # -- what a handle stands for --
    def locate(self, raw):
        """Everything the request names by a handle (`names`), found in the state the request is decided
        from: what the observation would give now under that handle must be what the bot was given, in
        the container it was in (another one, or none, is NotShown), and the operation is handed the
        number, or for a thing that moves its raw row now (visible.Row), by what it looks like (Shown.found). A
        member that is no longer given (off the list, dead, not ours: the mask shows all three the same) is
        refused ("gone")."""
        op = self.op
        if not op.names:
            return
        now = visible.handles(raw, self.env.aside)
        self.now = now
        marks, things = self.marks, self.things
        for name in op.names:
            named = getattr(op, name)
            if named is None:
                continue
            if not isinstance(named, Named):
                raise Misdeclared(f"{op.kind}: {name} is a handle and was not resolved (frame.resolve)")
            which, was = f"{op.kind}: the {named.kind} {named.handle}", named.thing
            spec = visible.TABLES[named.table]
            container = spec.container
            if now.containers.get(container, named) != named.mark:
                raise NotShown(f"{which} is of another {container} than the decision's")
            if spec.look:
                thing, why = now.found(named.table, named.handle, was, named.beside)
                if why == "gone":
                    raise ActionError(f"the {named.kind} named is no longer in the list", reason="gone")
                if why:
                    raise NotShown(f"{which} is not told apart from another that looks the same")
            else:
                thing = now.thing(named.table, named.handle)
                if thing is None:
                    raise NotShown(f"{which} is not there any more")
            other = [name for name, value in was.what.items() if thing.what[name] != value]
            if other:
                raise NotShown(f"{which} is another than the one given ({', '.join(other)})")
            given_now = {one.row: one.what for one in (now.things(named.table) if spec.together else ())}
            for one in named.beside if spec.together else ():
                if given_now.get(one.row) != one.what:
                    raise NotShown(f"{which}: the {named.kind} {one.row.place} is another than the one given")
            setattr(op, name, thing.row if spec.look else named.handle)
            marks[container] = named.mark
            self.places[name] = (named.table, thing.row)
            of_it = named.beside if spec.together else (thing,)
            things.setdefault(named.table, []).extend(item for one in of_it for item in visible.held(named.table, one))
        self.held = self._holding(things)

    def _holding(self, things):
        mark = {"path": ".aside.containers", "want": self.marks, "lacks": []}
        return [mark, *(item for items in things.values() for item in items)]

    def becoming(self, steps):
        """The script with what each step makes of the things named (`then`) written out as what every state
        from that step on must show of them: made here, before the first input, from what was given alone."""
        lists, things = {}, dict(self.things)
        out = []
        for step in steps:
            for one in step.get("_then", ()):
                things[self.places[one.field][0]] = self._leaves(one, lists)
            out.append({**step, "becomes": self._holding(things)} if "_then" in step else step)
        return out

    def _leaves(self, one, lists):
        kind = self.op.kind
        asked = [self.places.get(name) for name in (one.field, *one.others)]
        table, row = asked[0] or (None, None)
        if row is None or any(other is None or (other[0], other[1].rows) != (table, row.rows) for other in asked):
            raise Misdeclared(f"{kind}: what becomes of {one.field}: it and {one.others} do not name things of a list")
        spec = visible.TABLES[table]
        given = {thing.row.place: thing for thing in self.now.things(table) if thing.row.rows == row.rows}
        rows = lists.get(row.rows)
        if rows is None:
            count = len(visible.at(self.now.raw, row.rows))
            rows = [dict(given[place].what) if place in given else OTHER for place in range(count)]
        numbered = all(thing.what.get(spec.handle) == place for place, thing in given.items())
        after = [
            {**one_row, spec.handle: place} if numbered and one_row != OTHER else one_row
            for place, one_row in enumerate(one.change(copy.deepcopy(rows), *(other.place for _, other in asked)))
        ]
        lists[row.rows] = after
        items = [{"path": row.rows, "count": len(after)}]
        for place, what in enumerate(after):
            thing = visible.Thing(visible.Row(f"{row.rows}[{place}]"), what, what)
            items += visible.held(table, thing) if what != OTHER else ()
        return items

    # -- the checks --
    def _met(self, kind, name, declared):
        if name not in declared:
            raise Misdeclared(f"{self.op.kind} yields the {kind} {name!r} and does not declare it")
        self.counts[kind, name] = count = self.counts.get((kind, name), 0) + 1
        check = f"{kind}:{name}" + (f"#{count}" if count > 1 else "")
        self.seen.append(check)
        return check not in self.without

    def _hold(self, item):
        if self._met("hold", item.name, self.op.holds) and item.problem:
            raise GameError(f"{self.op.kind}: {item.problem}")

    def _situation(self, raw, item):
        name = item.rule if isinstance(item.rule, str) else item.rule.__name__
        self.rules.append(name)
        why = situation(raw, item.rule)
        gate = item.gate
        if gate is not None and (gate.when is None or gate.when(raw)):
            if why is None:
                self.gates.append(read(gate.reading, want=gate.want))
            elif gate.problem is not None:
                shows = given(self.env.read(gate.reading), f"{self.op.kind}: the reading {gate.reading}")
                self._hold(Hold(gate.reading, gate.problem(why, shows)))
        if self._met("situation", name, (name,)) and why:
            raise ActionError(why, reason="situation")

    def _next(self, steps, send):
        """The operation's next word. What it refuses it yields: it raises no refusal of its own."""
        try:
            return steps.send(send)
        except (ActionError, NotShown, Malformed) as error:
            raise Misdeclared(f"{self.op.kind} raised {error!r}: a refusal is yielded, never raised") from error

    def decide(self, raw):
        """request(raw) run to its end: Done or Plan. Every refusal is raised from here, before
        anything is sent but readings."""
        steps = self.op.request(raw)
        send = None
        try:
            while True:
                item = self._next(steps, send)
                send = None
                if isinstance(item, Refuse):
                    if self._met("refuse", item.reason, self.op.refuses) and item.why:
                        raise ActionError(item.why, reason=item.reason)
                elif isinstance(item, Situation):
                    self._situation(raw, item)
                elif isinstance(item, Hold):
                    self._hold(item)
                elif isinstance(item, Read):
                    value = self.env.read(item.name, **item.args)
                    send = given(value, f"{self.op.kind}: the reading {item.name}")
                else:
                    raise Misdeclared(f"{self.op.kind}: request() yielded {item!r}")
        except StopIteration as end:
            return end.value

    def check(self, raw, plan):
        """What a plan is held to before its first input."""
        kind, steps = self.op.kind, plan.steps
        if not self.rules:
            raise Misdeclared(f"{kind} plans inputs without having asked the situation")
        routes = entry_routes(steps)
        where = raw.get("input")
        if not isinstance(where, dict):
            raise ReadingFailed(f"{kind}: the state does not say where input goes")
        for way, places in routes.items():
            if way not in where:
                raise ReadingFailed(f"{kind}: the state does not say where its {way} go")
            if where[way] not in places:
                raise GameError(
                    f"{kind}: the situation lets the request through, and by the same state its {way} go to "
                    f"{where[way]}, not to {' or '.join(places)}"
                )
        for rule in self.rules:
            uses = visible.USES.get(rule)
            if uses is not None and (
                set(uses) != set(routes) or any({*visible.places(uses, way)} - {*routes[way]} for way in uses)
            ):
                raise Misdeclared(f"{kind}: the rule {rule} asks where {sorted(uses)} go, the script uses {routes}")
        for route in [step["_opens"] for step in steps if "_opens" in step]:
            declared = visible.ROUTES.get(route)
            if declared is None:
                raise Misdeclared(f"{kind} opens or closes a window by no declared route: {route!r}")
            if not set(declared.rules) & set(self.rules):
                raise Misdeclared(
                    f"{kind} takes the route {route} and has not asked its precondition: {' or '.join(declared.rules)}"
                )
        for step in steps:
            if any(path.startswith((".errors", ".aside.impossible")) for path in step.get("turns", ())):
                raise Misdeclared(f"{kind}: {describe(step)} turns over what no declaration may: {step['turns']}")
        if any(step.get("picture") and (step is not steps[-1] or step["do"] != "park") for step in steps):
            raise Misdeclared(f"{kind}: only the final parking may end with a picture")
        if plan.order_ship and not any(step.get("_as") == self.op.declined_as and "watch" in step for step in steps):
            raise Misdeclared(f"{kind}: the picture names no checked input")
        if plan.order_ship and not steps[-1].get("picture"):
            raise Misdeclared(f"{kind}: an answer from a picture requires the final parked loop")
        watched = [step for step in steps if "watch" in step]
        if watched and self.op.declined_as is None:
            raise Misdeclared(f"{kind} watches an input and names no decline")
        points = any(step["do"] == "point" for step in steps)
        for step in watched:
            if points and step["turns"] and "marks" not in step:
                raise Misdeclared(
                    f"{kind} points and watches an input that turns something over: a decline is not proved"
                )
            if not {*step.get("marks", ())} <= {*step["turns"]}:
                raise Misdeclared(f"{kind}: {describe(step)} marks what it does not turn over: {step['marks']}")
        for step in steps:
            if "watch" not in step and {"marks", "shown", "asked"} & {*step}:
                raise Misdeclared(f"{kind}: {describe(step)} watches nothing, and says what a declined one does")
            if "shown" in step and step["shown"]["loops"] < 1:
                raise Misdeclared(f"{kind}: {describe(step)}: a decline shown in no loop is the watched reading's")
        self.pressed(steps)
        self.goes(steps)
        self.answered(steps)

    def pressed(self, steps):
        """From a press to its release the script points, reads and lets loops run, and points at least once
        (else it is a click): no other input, no parking, nothing that could end the script with the button
        down. (A watched input parks the pointer where the game declines it.)"""
        kind, down, pointed, moved = self.op.kind, False, False, False
        for step in steps:
            do = step["do"]
            if down and (do not in ("point", "loops", "read", "release") or step.get("ends")):
                raise Misdeclared(f"{kind}: {describe(step)} with the button down")
            if do == "release" and not (down and moved):
                raise Misdeclared(f"{kind}: a release with nothing pressed, or pressed and not moved (a click)")
            if do == "press" and not pointed:
                raise Misdeclared(f"{kind}: a press with nothing pointed at")
            if do == "point" and "carries" in step and not down:
                raise Misdeclared(f"{kind}: {describe(step)} says what is carried, and nothing is")
            if do in ("press", "release"):
                down, moved = do == "press", False
            elif do == "point":
                pointed = moved = True
            elif do == "park":
                pointed = False
        if down:
            raise Misdeclared(f"{kind}: the script ends with the button down")

    def goes(self, steps):
        """What becomes of a thing named is said of a thing named, and by a step every script reaches."""
        ended = False
        for step in steps:
            for one in step.get("_then", ()):
                if ended:
                    raise Misdeclared(
                        f"{self.op.kind}: {describe(step)} may not be reached, and {one.field} goes there"
                    )
                if self.places.get(one.field) is None:
                    raise Misdeclared(f"{self.op.kind}: {one.field} names nothing that could go")
            ended = ended or bool(step.get("ends"))

    def answered(self, steps):
        """The reply to every key and click is held to the plan before the next step that gives the
        game anything, the parking included; and a request held to an end state holds it."""
        kind = self.op.kind
        owed = None  # the input whose reply nothing has been held to yet
        for step in steps:
            if step["do"] in GIVEN:
                if owed is not None:
                    raise Misdeclared(f"{kind} gives {describe(step)} before the reply to {describe(owed)} is held")
                # (what a press takes hold of is held with it)
                owed = step if step["do"] in INPUTS and not {"watch", "_then"} & {*step} else None
                owed = None if step["do"] == "press" else owed
            elif step["do"] == "read" and "want" in step:
                owed = None
        if self.op.result == HELD and owed is not None and not self.op.holds:
            raise Misdeclared(f"{kind} is held to an end state, and nothing holds it after {describe(owed)}")

    def run(self, plan):
        """The script, and what follows it. From here on the one refusal is a decline that was shown."""
        try:
            outcome = self.script(plan)
        except (ActionError, NotShown, Malformed) as error:
            raise Misdeclared(f"{self.op.kind}: a refusal after the script was sent: {error!r}") from error
        if isinstance(outcome, Refusal):  # decline()'s alone (script)
            raise ActionError(outcome.message, reason=outcome.reason, turned=list(outcome.turned))
        return outcome

    def script(self, plan):
        """The script, in one command. -> the request's result, or the Refusal of a shown decline."""
        op, env, steps = self.op, self.env, self.becoming(plan.steps)
        if plan.order_ship:
            watched = next(step for step in steps if step.get("_as") == op.declined_as)
            watched["order_ship"] = plan.order_ship
        packet = env.run(told(steps), None if plan.sections is None else list(plan.sections), self.held)
        answer = packet.get("result")
        unlike = shape.answer_fault(answer, steps)
        if unlike:
            raise ReadingFailed(f"{op.kind}: the answer is not of the form the bridge gives: {unlike}")
        if "stop" in answer:  # nothing more is sent: the state is the evidence
            stop = answer["stop"]
            step = steps[stop["step"] - 1]
            detail = json.dumps({name: stop[name] for name in stop if name not in ("step", "why")}, sort_keys=True)
            fault = f"{op.kind}: step {stop['step']} ({describe(step)}): {stop['why']} {detail}"
            if not any(before["do"] in GIVEN for before in steps[: stop["step"]]):
                fault += " (before any input)"
            try:  # the state the script stopped in, for the run's record; the stop is the fault either way
                env._take(packet, plan.sections, playing=True)
            except ReadingFailed as unread:
                fault += f"; and the state it stopped in: {unread}"
            raise GameError(fault)
        after = env._take(packet, plan.sections, playing=True)
        left = (env.aside or {}).get("impossible")
        if left:
            raise GameError(f"{op.kind}: the script ended in a state it began and did not end: {', '.join(left)}")
        done = answer["steps"]
        planned = planned_loops(steps[:done])
        if "declined" in answer:  # the loops in which the game shows it
            planned += steps[done].get("shown", {}).get("loops", 0)
            last_input = answer["declined"]["turned"][-1]["step"]
            planned += int(steps[last_input - 1].get("picture", False))
        if answer["loops"] != planned:
            raise GameError(
                f"{op.kind}: the game's loop ran {answer['loops']} times for {done} steps, the plan says {planned}"
            )
        got = Got(steps, answer["readings"])
        if "declined" in answer:
            outcome = self.decline(plan, answer["declined"], {**after, "aside": env.aside}, got)
        else:
            outcome = self.finish(op.after(seen(after, plan.sections, op.kind), got), plan)
            if isinstance(outcome, Refusal):
                raise Misdeclared(
                    f"{op.kind}: after() answers with a refusal, which only a shown decline is: {outcome!r}"
                )
        ship = plan.order_ship
        if ship is None:
            return outcome

        # Pointing draws outstanding orders (e.g. return_stations) before the right click.
        before = answer.get("order_picture")
        fault = shape.order_picture_fault(before, after[ship]["rooms"])
        if fault:
            raise ReadingFailed(f"{op.kind}: {fault}")
        before = {key: before[key] for key in ("drawn", "destinations")}
        parked = {key: after[ship][key] for key in ("drawn", "destinations")}
        if self.evidence is not None:
            self.evidence[watched["watch"]["name"]] = got[op.declined_as]
            picture = {"ship": ship, "before": before, "after": parked}
            if self.start_picture != before:
                picture["start"] = self.start_picture
            self.evidence["order_picture"] = picture
        if visible.destinations(before) != self.masked(after)[ship]["destinations"]:
            if isinstance(outcome, Refusal):
                raise GameError(f"{op.kind}: the watched member stayed put but the destination marks changed")
            return outcome
        if isinstance(outcome, Refusal):
            return outcome
        turned = {path for item in answer["turned"] for path in item["paths"]}
        return Refusal(op.declined_as, "the order changed nothing that is shown", tuple(sorted(turned)))

    def decline(self, plan, declined, after, got):
        """The game left a watched input without effect. Shown, or it is a fault: the whole state
        right after it equals the state right before it, what is told beside both included, apart from
        what the game writes for a declined input (the operation's marks). The two are states received
        like any other, and held to all a state a request is decided from is. `after`: the reply's own
        state, which is the one right after the input unless the pointer was parked or loops ran since."""
        op = self.op
        at = declined["step"]
        proof = []
        for state in (declined["before"], declined.get("after", after)):
            raw, aside = parts(state)
            found = unlike(raw, aside, None, playing=True)
            if found:
                raise ReadingFailed(f"{op.kind}: the state around the declined input is not of its form: {found}")
            decidable(raw, aside, op.kind)
            raw.pop("rng_trace", None)  # a tool's count of the draws, no state of the game (lua/frame.lua, across)
            proof.append((raw, aside))
        (before, beside), (after, beside_after) = proof
        changed = changes(op.marks(before, after), after) + changes(beside, beside_after, ".aside")
        # an input that turns nothing over has nothing a check of the harness's could take out: equal, whole
        step = plan.steps[at - 1]
        asked = not step.get("marks", step["turns"]) or self._met("hold", "declined_unchanged", ("declined_unchanged",))
        if asked and changed:
            raise GameError(f"{op.kind}: the game declined the input and the state changed: {changed[:5]}")
        inputs = sum(1 for step in plan.steps[: at - 1] if step["do"] in INPUTS)
        outcome = self.finish(op.declined(inputs, seen(before, None, op.kind), got), plan, final=False)
        if isinstance(outcome, Refusal):
            turned = {path for item in declined["turned"] for path in item["paths"]}
            return Refusal(outcome.reason, outcome.message, tuple(sorted(turned)))
        if not isinstance(outcome, Done):
            raise Misdeclared(f"{op.kind}: declined() returned {outcome!r}")
        return outcome.value

    def finish(self, steps, plan, final=True):
        """after() or declined() run to its end: holds, and the advances the plan stated."""
        send = None
        try:
            while True:
                item = self._next(steps, send)
                send = None
                if isinstance(item, Hold):
                    self._hold(item)
                elif isinstance(item, Advance) and final:
                    if not any(item is stated for stated in plan.advances):
                        raise Misdeclared(f"{self.op.kind}: an advance the plan did not state: {item.what}")
                    send = self.advance(item)
                else:
                    raise Misdeclared(f"{self.op.kind}: yielded {item!r} after the script")
        except StopIteration as end:
            return end.value

    def advance(self, rule):
        """Unpaused game time under the rule stated in the plan. -> ({"frames", "interrupted"}, raw)"""
        env = self.env
        total = {"frames": 0, "interrupted": None}
        sections = list(rule.sections)
        while total["frames"] < rule.max_frames:
            left = rule.max_frames - total["frames"]
            frames = min(rule.chunk, left)
            info, raw = env.step(frames, most=left, sections=sections)
            raw = seen(raw, sections, rule.what)
            total["frames"] += info["frames"]
            total["interrupted"] = info.get("interrupted")
            if rule.until(raw) and (info.get("interrupted") or not raw["jumping"]):
                return total, raw
            if info.get("interrupted") == "gameover":  # the run ended on the way: an outcome
                return total, raw
            if info.get("interrupted"):
                raise GameError(f"{rule.what} was interrupted before it arrived: {info['interrupted']}")
        raise GameError(f"{rule.what} did not arrive within {rule.max_frames} frames")

    def passage(self, rule):
        """The request's game time (Passing). -> {"frames", "stopped", "changes"}: nothing in it but what
        follows from the masked observations (the frames are the count of what passed between them)."""
        if not self.rules:
            raise Misdeclared(f"{self.op.kind} lets game time pass without having asked the situation")
        if self.op.time != ASKED:
            raise Misdeclared(f"{self.op.kind} lets game time pass and does not say so")
        env = self.env
        if not env.mode.get("fixed"):
            raise Misdeclared(f"{self.op.kind} counts game time in frames, and the clock is not fixed")
        before = self.masked(env.current())
        kept = env.kept[1] if env.kept is not None and env.kept[0] == env.frames else None
        # the loop that asks may leave less game time than the request takes (runner.Asking: a limit of game time
        # cuts an advance to what is left of it); the answer then says "limit" where it would say "cap"
        left = getattr(env, "time_left", None)
        most = rule.frames if left is None else max(1, min(rule.frames, left))
        total = 0
        while True:
            info, raw = env.step(min(rule.chunk, most - total))
            over = info["frames"] - min(rule.chunk, most - total)
            total += info["frames"]
            after = self.masked(raw)
            if over > 0 and not rule.late(before, after, over):
                raise ReadingFailed(f"{rule.what}: {over} frames more than were asked for, and no arrival in them")
            stands, told = rule.stands(after), info.get("interrupted")
            if stands != told:
                raise GameError(f"{rule.what}: the bridge says {told!r} stopped the game, the observation {stands!r}")
            look = rule.look(before, after, kept)
            kept = look.kept
            env.kept = (env.frames, kept)
            if env.boundaries is not None:
                env.boundaries.append(after)
            if not (raw["gameover"] or raw.get("victory")):
                decidable(raw, env.aside, rule.what)
            stopped = look.stopped or (("cap" if most == rule.frames else "limit") if total >= most else None)
            if stopped is not None:
                return {"frames": total, "stopped": stopped, "changes": list(look.changes)}
            before = after

    def masked(self, raw):
        try:
            observation = visible.mask(raw, self.env.heard())
        except visible.ObservationError as error:
            raise ReadingFailed(f"{self.op.kind}: {error}") from error
        if not observation["started"]:
            raise GameError(f"{self.op.kind}: the game is not in a run any more")
        return observation


def describe(step):
    """A step in a few words, for a fault's message."""
    what = step.get("hotkey") or step.get("code") or step.get("at") or step.get("name") or step.get("button") or ""
    return f"{step['do']} {what}".strip()


def perform(env, action, shown=None, evidence=None):
    """Carry out one request. shown: what the bot was given at the decision (visible.handles); None: the
    decision is now. -> its result; Malformed, NotShown; ActionError when refused or declined; GameError
    when the environment failed."""
    return Request(env, make(action), evidence=evidence).perform(shown)
