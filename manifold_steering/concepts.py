"""Concepts with known order structure, phrased so the answer is the next token."""
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def _q(unit, plural=None):
    plural = plural or unit + "s"
    return lambda k: f"{NUM[k]} {unit if k == 1 else plural}"


CONCEPTS = {
    "weekdays": dict(
        label="Days of the week", geometry="circle", offsets=range(1, 8), amount=_q("day"),
        values=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        templates=["Q: What day is {k} after {z}?\nA: It is",
                   "The day that comes {k} after {z} is",
                   "Q: Today is {z}. What day will it be in {k}?\nA: It will be"]),
    "months": dict(
        label="Months of the year", geometry="circle", offsets=range(1, 7), amount=_q("month"),
        values=["January", "February", "March", "April", "May", "June", "July", "August",
                "September", "October", "November", "December"],
        templates=["Q: What month is {k} after {z}?\nA: It is",
                   "The month that comes {k} after {z} is",
                   "Q: It is {z} now. What month will it be in {k}?\nA: It will be"]),
    "hours": dict(
        label="Clock hours", geometry="circle", offsets=range(1, 7), amount=_q("hour"),
        values=NUM[1:13],
        templates=["Q: It is {z} o'clock. What hour will the clock show in {k}?\nA: It will show",
                   "On a twelve-hour clock, {k} after {z} o'clock the hour hand points to",
                   "Q: The clock reads {z}. What does it read {k} later?\nA: It reads"]),
    "notes": dict(
        label="Musical note names", geometry="circle", offsets=range(1, 7), amount=_q("step"),
        values=["C", "D", "E", "F", "G", "A", "B"],
        templates=["Q: In the C major scale, which note is {k} above {z}?\nA: It is",
                   "Going up the white keys of a piano, the note {k} above {z} is",
                   "Q: Start on the note {z} and go up {k} in C major. Which note do you reach?\nA: You reach"]),
    "zodiac": dict(
        label="Zodiac signs", geometry="circle", offsets=range(1, 5), amount=_q("sign"),
        values=["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio",
                "Sagittarius", "Capricorn", "Aquarius", "Pisces"],
        templates=["Q: Which zodiac sign comes {k} after {z}?\nA: It is",
                   "In the zodiac, the sign {k} after {z} is",
                   "Q: Starting from {z}, move forward {k} in the zodiac. Where do you land?\nA: You land on"]),
    "letters": dict(
        label="Letters of the alphabet", geometry="line", offsets=range(1, 5), amount=_q("letter"),
        values=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        templates=["Q: Which letter comes {k} after {z} in the alphabet?\nA: It is",
                   "In the alphabet, the letter {k} after {z} is",
                   "Q: Start at the letter {z} and move forward {k}. Which letter do you reach?\nA: You reach"]),
    "ages": dict(
        label="Numbers ten to twenty", geometry="line", offsets=range(1, 5), amount=_q("year"),
        values=["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                "eighteen", "nineteen", "twenty"],
        templates=["Q: Alice is {z}. Bob is {k} older than Alice. How old is Bob?\nA: Bob is",
                   "A child who is {z} years old will, {k} later, be",
                   "Q: Sam is {z} years old. How old will Sam be in {k}?\nA: Sam will be"]),
    "rainbow": dict(
        label="Rainbow colors", geometry="line", offsets=range(1, 4), amount=_q("color"),
        values=["red", "orange", "yellow", "green", "blue", "indigo", "violet"],
        templates=["Q: In the rainbow, which color comes {k} after {z}?\nA: It is",
                   "In the order of the rainbow, the color {k} after {z} is",
                   "Q: Going through the rainbow from {z}, move {k} toward violet. Which color is it?\nA: It is"]),
    "planets": dict(
        label="Planets by distance from the Sun", geometry="line", offsets=range(1, 4), amount=_q("planet"),
        values=["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"],
        templates=["Q: Which planet is {k} farther from the Sun than {z}?\nA: It is",
                   "Counting outward from the Sun, the planet {k} after {z} is",
                   "Q: Starting at {z} and moving {k} away from the Sun, which planet do you reach?\nA: You reach"]),
}


def build_prompts(spec):
    """-> list of (prompt, class index, template index)."""
    vals, n = spec["values"], len(spec["values"])
    out = []
    for ti, tpl in enumerate(spec["templates"]):
        for zi, z in enumerate(vals):
            for k in spec["offsets"]:
                a = zi + k
                if spec["geometry"] == "circle":
                    a %= n
                elif a >= n:
                    continue
                out.append((tpl.format(k=spec["amount"](k), z=z), a, ti))
    return out
