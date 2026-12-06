"""A complete example task family in one file: "how many red stripes?"

Use it without touching the package:

    vtf --plugin examples/stripes_family.py generate --families stripes --images 12 --dataset vtf_out/stripes
    vtf verify --dataset vtf_out/stripes          # (keep --plugin on every command, or export VTF_PLUGINS)

A family needs four things:
  sample_dials  the controlled factors for one image, scaled by difficulty
  generate      draw the image and return its tasks with the correct answer
  verify        prove the answer a second, independent way (here: by scanning the PNG's pixels)
  distractors   plausible wrong answers, so errors can be classified automatically
"""

from vtf.core import canvas as cv
from vtf.core.family import Check, TaskFamily, register
from vtf.core.rng import randint, sample
from vtf.core.task import Answer
from vtf.verify import pixels as px

N_TARGET = {"easy": (2, 4), "medium": (5, 8), "hard": (9, 13), "extreme": (14, 18)}
OTHER_COLOURS = ["blue", "green", "orange", "purple"]


@register
class StripesFamily(TaskFamily):
    name = "stripes"
    capability = "counting"
    description = "count red vertical stripes among stripes of other colours"

    def sample_dials(self, rng, item):
        lo, hi = N_TARGET[item.difficulty]
        n_red = randint(rng, lo, hi)
        return {"n_red": n_red, "n_other": randint(rng, n_red // 2, n_red),
                "others": sample(rng, OTHER_COLOURS, 2), "width_px": 6 if item.difficulty == "extreme" else 10}

    def generate(self, rng, dials, ctx, item):
        fig, ax, W, H = cv.canvas(ctx.render)
        colours = ["red"] * dials["n_red"] + [dials["others"][i % 2] for i in range(dials["n_other"])]
        colours = [colours[i] for i in rng.permutation(len(colours))]
        gap = W / (len(colours) + 1)
        for i, c in enumerate(colours):
            x = gap * (i + 1)
            ax.plot([x, x], [60, H - 60], color=cv.rgb(c), linewidth=cv.lw(dials["width_px"], ctx.render),
                    solid_capstyle="butt")
        image, _ = cv.save(fig, ctx, item.base_id)
        n = dials["n_red"]
        return [self.make_task(
            item, dials, id=f"{item.base_id}-q0", subtype="stripes", template="stripes.count",
            image=image,
            questions=["How many red vertical stripes are in the image?",
                       "Count the red stripes. How many are there?"],
            answer=Answer("count", n, 0, None, [0, 30]),
            distractors={"off_by_one": n + 1, "counted_all": len(colours)},
            meta={"colours": colours},
        )]

    def verify(self, task, ctx):
        img = px.load_rgb(ctx.root / task.image)
        middle_row = img.shape[0] // 2
        runs = px.count_runs(px.mask_color(img, cv.rgb("red"))[middle_row], min_len=2)
        return [
            Check("answer_recomputed", task.meta["colours"].count("red") == task.answer.value),
            Check("pixel_red_runs", runs == task.answer.value,
                  f"red runs on the middle scan line = {runs}, expected {task.answer.value}"),
        ]

    def classify_error(self, task, value):
        if value == len(task.meta["colours"]):
            return "counted_all"
        return None
