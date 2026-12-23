{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set resources = [input, output] %}
"""Synthetic pairs, and a reader that recognizes what an output shows. For the demo and the tests.

Every pair shows one of 12 concepts: a color and a shape.{% if "audio" in resources %} In a sound, the color is the pitch and the
shape is the number of pulses.{% endif %}

"""

{% if output == "text" %}
import re

{% endif %}
import numpy as np

from .config import PreprocessingConfig
from .files import Content

COLORS = ("red", "green", "blue", "yellow")
SHAPES = ("circle", "cross", "triangle")
Concept = tuple[str, str]
CONCEPTS: list[Concept] = [(color, shape) for color in COLORS for shape in SHAPES]
{% if "text" in resources %}

# The other words make every text different. They carry no information about the concept.
DAYS = {
    "Monday": "El lunes",
    "Tuesday": "El martes",
    "Wednesday": "El miércoles",
    "Thursday": "El jueves",
    "Friday": "El viernes",
    "Saturday": "El sábado",
    "Sunday": "El domingo",
}
NAMES = ("Ana", "Leo", "Mia", "Hugo", "Vera", "Iris", "Omar", "Noa")
VERBS = {
    "drew": "dibujó",
    "found": "encontró",
    "saw": "vio",
    "chose": "eligió",
    "bought": "compró",
    "lost": "perdió",
}
{% if pair == "T2T" %}
SPANISH = {
    "red": "rojo",
    "green": "verde",
    "blue": "azul",
    "yellow": "amarillo",
    "circle": "un círculo",
    "cross": "un aspa",
    "triangle": "un triángulo",
}
{% endif %}
{% endif %}
{% if "image" in resources %}

RGB = {
    "red": (210, 60, 50),
    "green": (60, 170, 80),
    "blue": (60, 100, 210),
    "yellow": (225, 195, 50),
}
DARK = 40
{% endif %}
{% if "audio" in resources %}

PITCH = {"red": 350.0, "green": 700.0, "blue": 1400.0, "yellow": 2800.0}
PULSES = {"circle": 1, "cross": 2, "triangle": 3}
{% endif %}


def draw_concepts(number: int, rng: np.random.Generator) -> list[Concept]:
    """Choose the concepts of the synthetic pairs. All of them appear about equally often.

    Args:
        number: Number of pairs.
        rng: Random generator.

    Returns:
        One concept for each pair.
    """
    order = rng.permutation(number) % len(CONCEPTS)
    return [CONCEPTS[position] for position in order]


def make_pair(
    concept: Concept, position: int, rng: np.random.Generator, limits: PreprocessingConfig
) -> tuple[Content, Content]:
    """Create an input and the output that belongs to it.

    Args:
        concept: What both sides show.
        position: Number of the pair.{% if "text" in resources %} Different numbers give different texts.{% endif %}

        rng: Random generator.
        limits: Limits of both sides.

    Returns:
        Input and output.
    """
{% if pair == "T2T" %}
    english, spanish = _write_text(concept, position)
    return spanish, english
{% elif pair == "I2I" %}
    clean = _draw_image(concept, rng, limits.output.height, limits.output.width)
    return _add_noise(clean, 25.0, rng), _add_noise(clean, 2.0, rng)
{% elif pair == "A2A" %}
    clean = _play_sound(concept, rng, limits.output.sample_rate, limits.output.seconds)
    return _add_noise(clean, 0.05, rng), _add_noise(clean, 0.002, rng)
{% else %}
{% for side, kind in [["input", input], ["output", output]] %}
{% if kind == "text" %}
    {{ side }}_side: Content = _write_text(concept, position)
{% elif kind == "image" %}
    image = _draw_image(concept, rng, limits.{{ side }}.height, limits.{{ side }}.width)
    {{ side }}_side: Content = _add_noise(image, 4.0, rng)
{% else %}
    sound = _play_sound(concept, rng, limits.{{ side }}.sample_rate, limits.{{ side }}.seconds)
    {{ side }}_side: Content = _add_noise(sound, 0.002, rng)
{% endif %}
{% endfor %}
    return input_side, output_side
{% endif %}
{% if "text" in resources %}


def _write_text(concept: Concept, position: int) -> {{ "tuple[str, str]" if pair == "T2T" else "str" }}:
    color, shape = concept
    # A step without a common divisor visits all 336 combinations before one is repeated.
    number = (position * 97 + position // 336) % 336
    day, name = list(DAYS)[number % 7], NAMES[number // 7 % 8]
    verb = list(VERBS)[number // 56]
    # One more word, so that the same combination and concept never give the same text.
    place = position // 336 % 9 + 2
{% if pair == "T2T" %}
    english = f"On {day}, {name} {verb} a {color} {shape} at {place}."
    words = f"{VERBS[verb]} {SPANISH[shape]} {SPANISH[color]} a las {place}"
    return english, f"{DAYS[day]}, {name} {words}."
{% else %}
    return f"On {day}, {name} {verb} a {color} {shape} at {place}."
{% endif %}
{% endif %}
{% if "image" in resources %}


def _draw_image(concept: Concept, rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    color, shape = concept
    size = min(height, width) / 32
    rows, columns = np.mgrid[0:height, 0:width]
    down = (rows - (height - 1) / 2) / size + rng.uniform(-4, 4)
    right = (columns - (width - 1) / 2) / size + rng.uniform(-4, 4)
    radius = rng.uniform(7, 10)
    if shape == "circle":
        inside = down**2 + right**2 <= radius**2
    elif shape == "cross":
        long, short = np.maximum(abs(down), abs(right)), np.minimum(abs(down), abs(right))
        inside = (long <= radius) & (short <= radius * 0.33)
    else:
        inside = (down <= radius * 0.8) & (abs(right) <= (down + radius) * 0.6)
    picture = np.full((3, height, width), float(DARK))
    picture[:, inside] = np.array(RGB[color])[:, None] * rng.uniform(0.9, 1.1)
    return picture
{% endif %}
{% if "audio" in resources %}


def _play_sound(
    concept: Concept, rng: np.random.Generator, sample_rate: int, seconds: float
) -> np.ndarray:
    color, shape = concept
    # All lengths are shares of the whole sound.
    time = np.arange(round(sample_rate * seconds)) / (sample_rate * seconds)
    pulses, length, pause = PULSES[shape], rng.uniform(0.13, 0.17), rng.uniform(0.10, 0.14)
    start = rng.uniform(0.03, 0.97 - pulses * length - (pulses - 1) * pause)
    volume = np.zeros(len(time))
    for pulse in range(pulses):
        begin = start + pulse * (length + pause)
        volume += np.clip(np.minimum(time - begin, begin + length - time) / 0.01, 0, 1)
    pitch = PITCH[color] * rng.uniform(0.95, 1.05)
    wave = np.sin(2 * np.pi * pitch * time * seconds + rng.uniform(0, 2 * np.pi))
    return np.asarray(rng.uniform(0.3, 0.6) * volume * wave)
{% endif %}
{% if resources != ["text", "text"] %}


def _add_noise(clean: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    noisy = clean + rng.normal(0, strength, clean.shape)
{% if "image" in resources and "audio" in resources %}
    # Images have three dimensions, sounds have one.
    if clean.ndim == 3:
        return noisy.clip(0, 255).astype(np.uint8)
    return noisy.clip(-1, 1).astype(np.float32)
{% elif "image" in resources %}
    return noisy.clip(0, 255).astype(np.uint8)
{% else %}
    return noisy.clip(-1, 1).astype(np.float32)
{% endif %}
{% endif %}


{% if output == "text" %}
def read_concept(content: Content, limits: PreprocessingConfig) -> Concept | None:
    """Recognize the concept in an output, with simple rules.

    Args:
        content: A text.
        limits: Limits of both sides.

    Returns:
        The concept, or None unless the text names exactly one color and one shape.
    """
    words = re.findall(r"\w+", str(content).lower())
    colors = [word for word in words if word in COLORS]
    shapes = [word for word in words if word in SHAPES]
    return (colors[0], shapes[0]) if len(colors) == len(shapes) == 1 else None
{% elif output == "image" %}
def read_concept(content: Content, limits: PreprocessingConfig) -> Concept | None:
    """Recognize the concept in an output, with simple rules.

    Args:
        content: Colors from 0 to 255, by channel, row and column.
        limits: Limits of both sides.

    Returns:
        The concept, or None if nothing stands out from the background.
    """
    colors = np.moveaxis(np.asarray(content, dtype=float), 0, -1)
    if colors.shape[-1] == 1:
        return None
    contrast = abs(colors - np.median(colors.reshape(-1, 3), axis=0)).max(axis=-1)
    inside = contrast > 0.5 * np.percentile(contrast, 97)
    if inside.sum() < 0.02 * inside.size or inside.all():
        return None
    direction = colors[inside].mean(axis=0) - np.median(colors[~inside], axis=0)

    def agreement(color: str) -> float:
        expected = np.array(RGB[color], dtype=float) - DARK
        return float(direction @ expected / np.linalg.norm(expected))

    rows, columns = np.flatnonzero(inside.sum(axis=1) >= 2), np.flatnonzero(inside.sum(axis=0) >= 2)
    if not len(rows) or not len(columns):
        return None
    box = inside[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    third = max(1, len(box) // 3)
    # A triangle is wide at the bottom. A circle fills more of its box than a cross.
    if box[-third:].mean() - box[:third].mean() > 0.3:
        shape = "triangle"
    else:
        shape = "circle" if box.mean() > 0.67 else "cross"
    return max(COLORS, key=agreement), shape
{% else %}
def read_concept(content: Content, limits: PreprocessingConfig) -> Concept | None:
    """Recognize the concept in an output, with simple rules.

    Args:
        content: A sound by time.
        limits: Limits of both sides.

    Returns:
        The concept, or None if the sound is silent or has another number of pulses.
    """
    sound = np.asarray(content, dtype=float)
    part = max(1, len(sound) // 40)
    loudness = np.sqrt((sound[: len(sound) // part * part].reshape(-1, part) ** 2).mean(axis=1))
    loudness = np.convolve(loudness, [0.25, 0.5, 0.25], mode="same")
    loud = np.percentile(loudness, 95)
    if loud < 0.01:
        return None
    pulses, playing = 0, False
    for level in loudness:
        if not playing and level > 0.5 * loud:
            pulses, playing = pulses + 1, True
        elif playing and level < 0.25 * loud:
            playing = False
    strength = abs(np.fft.rfft(sound))
    frequencies = np.fft.rfftfreq(len(sound), 1 / limits.output.sample_rate)
    strength[frequencies < 200] = 0
    pitch = frequencies[strength.argmax()]
    if pitch <= 0 or pulses not in PULSES.values():
        return None
    color = min(COLORS, key=lambda name: abs(np.log(pitch / PITCH[name])))
    return color, next(shape for shape, number in PULSES.items() if number == pulses)
{% endif %}
