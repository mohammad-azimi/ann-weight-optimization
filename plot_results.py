import argparse
from pathlib import Path

from annopt.plots import generate_plots


def main():
    parser = argparse.ArgumentParser(description="Regenerate figures from saved experiment results.")
    parser.add_argument("--results", type=Path, default=Path("results/reference"))
    arguments = parser.parse_args()
    generate_plots(arguments.results)
    print("Figures saved to " + str((arguments.results / "figures").resolve()))


if __name__ == "__main__":
    main()
