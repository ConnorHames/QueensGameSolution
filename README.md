# Queens Game Solver

A Python program that solves [Queens](https://www.linkedin.com/games/queens/), LinkedIn's daily logic puzzle, from a screenshot. It reads the board from the image, finds the solution and draws the queens onto it.

![A solved 9x9 Queens board](test.png)

## The puzzle

Place queens on a coloured grid so that:

- every row, column and colour region has exactly one queen
- no two queens touch, not even diagonally

## Getting started

You need Python 3, [NumPy](https://numpy.org/) and [Pillow](https://python-pillow.org/).

```bash
git clone https://github.com/ConnorHames/QueensGameSolution.git
cd QueensGameSolution
pip install numpy pillow
python QueensAnswer.py
```

Enter the path to your screenshot when asked:

```
Enter the path to your puzzle image (e.g., 'puzzle.png'): test.png
Detected grid size: 9x9
Solved
```

The solved board opens in your default image viewer. Run the program from the project folder so that it can find `queen.png`.

### Taking a screenshot

- Crop it to the board only, with nothing around the outer border. The image must be square, to within about 2%.
- Save it as a PNG. JPEG compression changes the colours the program relies on.
- Use an empty board, so that queens or X marks don't cover the colours.

## How it works

1. **Find the grid size.** The image is converted to black and white, then scanned along one vertical and one horizontal line. Each long run of colour between black lines counts as a square.
2. **Identify the regions.** An N×N board has N regions, so after black is set aside, the N most common colours are taken as the regions. Rarer colours are treated as compression artifacts and ignored.
3. **Map each square.** Pixels near the middle of each square are sampled until one matches a region colour. The result is a grid of region numbers.
4. **Solve.** A recursive backtracking search places one queen per region, starting with the smallest region because it has the fewest options. Each queen rules out its row, its column and the squares touching its corners. If a region has no squares left, the search backs up and tries another position.
5. **Draw the answer.** A queen is pasted onto each solved square of the original screenshot.

## Project files

| File | Purpose |
| --- | --- |
| `QueensAnswer.py` | Reads the board, solves it and draws the result |
| `queen.png` | Queen image drawn on the solved board |
| `test.png` | Example 9×9 board |

## Limitations

- Regions must be solid colours separated by black lines.
- Each region needs its own distinct colour.

## Author

Connor Hames: [GitHub](https://github.com/ConnorHames), [LinkedIn](https://www.linkedin.com/in/connor-hames)

This is a personal project and isn't affiliated with LinkedIn.
