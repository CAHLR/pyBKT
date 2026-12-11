# pyBKT logo

![Every form of the logo, and the palette](png/overview.png)

This folder has the pyBKT logo: the SVG files, PNG exports, the palette and the script that generates them.

Designed by [Christian Murphy](https://github.com/ChristianMurphy) and [Zach Pardos](https://github.com/zpardos), with assistance from Claude, and input from [John Martin](https://github.com/gitsome). It was made for [CAHLR/pyBKT#104](https://github.com/CAHLR/pyBKT/issues/104). The wordmark is set in Inter Bold.

## What it means

There's more in the mark than you see at first. Try these eight questions before you open the answers. You don't need to know anything about BKT.

### Question 1

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pybkt-mark-dark.svg">
  <img src="pybkt-mark.svg" alt="pyBKT logo" width="160">
</picture>

Up close, an old newspaper photo is only dots. Squint at the mark, or lean back from the screen. **What do the dots add up to?**

- A glowing gold center
- A checkerboard
- The letter O

<details>
<summary>Answer</summary>

**A glowing gold center.** One dot on its own tells you nothing. Step back, and the dots blur into a gold core. Printers call this trick halftone, and the logo is one.

</details>

### Question 2

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pybkt-mark-dark.svg">
  <img src="pybkt-mark.svg" alt="pyBKT logo" width="160">
</picture>

Say each small blue dot is one answer a student gave on a practice question. A teacher reads those answers to find something out. **What is the gold core?**

- The student's grade
- What the student knows
- How many questions were asked

<details>
<summary>Answer</summary>

**What the student knows.** A teacher can see every answer, but can't see inside the student's head. Bayesian Knowledge Tracing, or BKT, estimates what a student knows from the answers they give. Your eye does something similar here when it builds the core out of separate dots.

</details>

### Question 3

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pybkt-mark-dark.svg">
  <img src="pybkt-mark.svg" alt="pyBKT logo" width="160">
</picture>

One right answer could be luck. Twenty are harder to explain away. **Why do the gold dots get bigger toward the middle?**

- Decoration
- The questions get harder
- BKT gets more sure as answers pile up

<details>
<summary>Answer</summary>

**BKT gets more sure as answers pile up.** After one answer, BKT is mostly guessing. After twenty, it has a much firmer idea of what the student knows. The bigger the dot, the firmer the belief.

</details>

### Question 4

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pybkt-mark-dark.svg">
  <img src="pybkt-mark.svg" alt="pyBKT logo" width="160">
</picture>

Now look closely at the grid, and count the dots along the three middle rows. **What isn't right?**

- Some dots are missing
- One dot is a different color
- The core is off-center

<details>
<summary>Answer</summary>

**Some dots are missing.** Eight dots are missing, and that is on purpose. This figure circles them.

<img src="explainer-gaps.svg" alt="The mark with a dashed ring around each of its eight gaps" width="240">

</details>

### Question 5

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pybkt-mark-dark.svg">
  <img src="pybkt-mark.svg" alt="pyBKT logo" width="160">
</picture>

The gaps spell something. The code is made of dots, and you read it with your fingertips. **Which code is it?**

- Morse code
- A QR code
- Braille

<details>
<summary>Answer</summary>

**Braille.** Each braille letter fits in a cell two dots wide and three dots tall. Some of the dots are raised, and which ones are raised tells you the letter. In the logo, a gap marks a raised dot. The three cells read b, k, t, and the figure labels each one.

<img src="explainer-cells.svg" alt="The mark with a box around each of its three braille cells, labeled B, K and T" width="240">

To check them, number the dots 1 to 3 down the left side of a cell and 4 to 6 down the right. Then b is dots 1 and 2, k is dots 1 and 3, and t is dots 2, 3, 4 and 5.

</details>

### Question 6

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pybkt-mark-dark.svg">
  <img src="pybkt-mark.svg" alt="pyBKT logo" width="160">
</picture>

Think back to what the gold core stands for. **Why spell the name with gaps and not with dots?**

- To save ink
- Because BKT is about something you can't see directly
- So it is easier to read

<details>
<summary>Answer</summary>

**Because BKT is about something you can't see directly.** Nobody drew the letters. You find them by noticing what is missing. BKT finds knowledge the same way. It never sees what a student knows, so it works that out from their answers.

</details>

### Question 7

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pybkt-mark-dark.svg">
  <img src="pybkt-mark.svg" alt="pyBKT logo" width="160">
</picture>

A braille dot is either raised or flat, with nothing in between. BKT sees each skill the same way. The skill is in one of two states, and you can't read either one off the worksheet. **What are the two states?**

- Right or wrong
- Easy or hard
- Not learned yet, or learned

<details>
<summary>Answer</summary>

**Not learned yet, or learned.** Right and wrong are what shows up on the worksheet. Underneath, BKT assumes the student either has the skill or doesn't have it yet. The two don't always line up. A student can guess right without the skill, or slip on a question they know how to do. That's why one answer isn't enough.

</details>

### Question 8

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pybkt-mark-dark.svg">
  <img src="pybkt-mark.svg" alt="pyBKT logo" width="160">
</picture>

Last one. pyBKT comes from a university research lab in California. **Whose colors are deep blue and gold?**

- UC Berkeley
- IKEA
- The Los Angeles Lakers

<details>
<summary>Answer</summary>

**UC Berkeley.** pyBKT comes out of a lab there, and the colors are Berkeley Blue and California Gold. Python's logo happens to be blue and yellow too, which is a nice coincidence. The mark doesn't copy Python's shape.

</details>

### A note on the braille

The braille is decoration. Nobody can feel it, and it shows the letters as gaps where braille has raised dots. Wherever you use the logo, give it plain alt text such as "pyBKT logo".

## Files

Each form comes in four variants. No suffix is for white and light backgrounds, `-dark` is for Berkeley Blue and dark backgrounds, and `-black` and `-white` are single-ink versions.

| Form | Files | Use it for |
| --- | --- | --- |
| Mark | `pybkt-mark*.svg` | The symbol alone, at 48px and larger |
| Small mark | `pybkt-mark-small*.svg` | 16 to 32px: favicons, nav bars, slide footers |
| Horizontal logo | `pybkt-logo-horizontal*.svg` | README header, website header, title slides |
| Stacked logo | `pybkt-logo-stacked*.svg` | Posters, stickers, square spaces that need the name |
| Avatar | `pybkt-avatar.svg` | GitHub organization, PyPI, app icons |
| Favicon | `favicon.svg`, `favicon.ico` | Websites. The SVG follows the browser's light or dark mode |
| Social preview | `social-preview.svg` | The repository's social preview image (1280x640) |

PNG exports of all of these are in [`png/`](png), with transparent backgrounds where the SVG has one.

`explainer-gaps.svg` and `explainer-cells.svg` are the figures in the answers above. They are not forms of the logo. `overview.svg` is the sheet at the top of this page.

The small mark is a separate drawing, not a scaled-down copy. It has 8 dots across where the full mark has 10, fills its box edge to edge and drops the size gradient: blue dots on the top and bottom rows, full-size gold dots between, and the same eight dots left out.

## Palette

| Name | Hex | Role |
| --- | --- | --- |
| Berkeley Blue | `#002676` | Field dots and wordmark on light; background on dark |
| California Gold | `#FDB515` | Core dots |
| Paper | `#F6F2E9` | Field dots on dark backgrounds |
| Black | `#111111` | Single-ink version on light |
| White | `#FFFFFF` | Single-ink version and wordmark on dark |

The same values are in [`tokens.css`](tokens.css) as CSS custom properties and in [`tokens.json`](tokens.json). Blue and gold are [Berkeley's brand colors](https://brand.berkeley.edu/visual-identity/color/).

## Using it

- **Backgrounds.** Use the default variant on white or light backgrounds and `-dark` on Berkeley Blue or dark ones. On photos or other colors, use `-black` or `-white`.
- **Clear space.** Keep a margin of one dot spacing (a tenth of the mark's width) clear around the logo. The mark and logo SVG files already include it; the small mark does not, so it can fill a favicon.
- **Minimum size.** Use the full mark at 48px or larger and the small mark below that, down to 16px.
- **Color.** Do not recolor the dots or swap blue and gold. Where color is not available, use the single-ink versions.
- **Shape.** Do not stretch, rotate, outline or add effects. Do not fill in the missing dots: they are the name.

## Regenerating

```bash
python docs/logo/build.py
```

```bash
CHROME=/path/to/chrome docs/logo/render.sh
```

`build.py` writes the SVG and token files and has no dependencies. `render.sh` refreshes the PNG and ICO exports and needs Chromium and ImageMagick.
