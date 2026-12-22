"""The sounds the game would have played, as the bridge's replies carry them (vanilla/vbridge.cpp, "sounds").

They travel beside the state, never in it. The bot is given of them, through the mask (visible.py, "what is heard",
which holds the table of the classes), a sound's class and time, which loops play, and the music. The game's name of a
sound, the call that asked for it, whose ship it is of and its volume stay in the run's record.
"""

from typing import NamedTuple

from .visible import MUSIC, MUTES, Loops, times_of_loops

FORMAT = 4  # what the bridge's records hold and mean (SOUNDS_FORMAT)

# who ran while the sound was asked for
ORIGINS = {
    "o": "outside",  # before the first loop of the application
    "s": "step",  # the simulation
    "p": "pause",  # the loop of the paused game
    "g": "panel",  # CommandGui::OnLoop, which follows either
    "l": "rest",  # the rest of CApp::OnLoop (menus, achievements)
    "i": "input",  # a player's input
    "b": "bridge",  # anything else the controller asked
    "d": "picture",  # between two loops: drawing
}
BRANCHES = {"s": "step", "p": "pause", "-": None}  # what the last loop had run of the game
KINDS = {"o": "once", "r": "once, asked to repeat", "+": "loop starts", "-": "loop stops"}
KINDS |= dict(zip("mu", MUTES, strict=True))  # the game mutes the loops, lets them sound: of no name ("-")


class Sound(NamedTuple):
    frame: int  # of its loop: the frame that simulates; where it simulates none, the last one completed
    loop: int  # loops of the application since the run started
    origin: str
    branch: str | None
    kind: str
    name: str
    site: int  # the call that asked
    volume: float  # as asked (below 0: the sample's own); 1 for a loop


def decode(text):
    """-> the sounds, in the order the game asked for them. ValueError: not whole."""
    sounds = []
    for record in text.split(";") if text else ():
        fields = record.split(",")
        try:
            frame, loop, origin, branch, kind, name, site, volume = fields
            sounds.append(
                Sound(
                    int(frame),
                    int(loop),
                    ORIGINS[origin],
                    BRANCHES[branch],
                    KINDS[kind],
                    name,
                    int(site, 16),
                    float(volume),
                )
            )
        except (ValueError, KeyError) as error:
            raise ValueError(f"sounds: not a record: {record!r}") from error
        if not name:
            raise ValueError(f"sounds: no name: {record!r}")
    return sounds


def music(word):
    """The bridge's word for the music (music_word) -> what the mask is given; None: it has seen no call that says.
    ValueError: none of its words ("unread": a list of tracks of which it cannot say whether they have two versions)."""
    if word != "unknown" and word not in MUSIC:
        raise ValueError(f"sounds: no word for the music: {word!r}")
    return None if word == "unknown" else word


class Hearing:
    """What a run has sounded, for whoever is given it: the sounds since the observation before, the loops as they
    were then (visible.Loops), what had been given by then of the loop of the application it fell in, and the music
    now. Fed by every reply in order, whoever asked; `given` marks an observation the bot was given."""

    def __init__(self):
        self.since = []
        self.loops = Loops()  # a run starts with no loop playing (FTLEnv.reset)
        self.before, self.told = self.loops.state(), []
        self.last = None  # the loop and frame of the last sound
        self.music = None

    def add(self, batch, playing, music):
        """The sounds of some replies, the loops the bridge holds as playing after the last of them, and the music
        then. ValueError: they do not fit."""
        try:
            times_of_loops(batch, self.last)
            for sound in batch:
                self.loops.take(sound.kind, sound.name)
        except ValueError as error:
            raise ValueError(f"sounds: {error}") from error
        self.last = (batch[-1].loop, batch[-1].frame) if batch else self.last
        if self.loops.playing != set(playing):
            raise ValueError(
                f"sounds: playing by the record {sorted(self.loops.playing)}, by the bridge {sorted(playing)}"
            )
        self.since += batch
        self.music = music

    def heard(self):
        """What the mask is given (and the run's record keeps beside the state)."""
        return {**self.before, "told": list(self.told), "sounds": list(self.since), "music": self.music}

    def given(self):
        if self.since:
            last = self.since[-1].loop
            told = {tuple(one) for one in self.told} | Loops(self.before).entries(self.since)
            self.told = sorted(list(one) for one in told if one[0] == last)
        self.since, self.before = [], self.loops.state()
