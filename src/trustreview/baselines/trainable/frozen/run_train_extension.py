#!/usr/bin/env python3
# Allow the existing E2/E3 scorers to evaluate the additional E8-B target train split.
import argparse
import runpy
import sys


original_add_argument = argparse.ArgumentParser.add_argument


def add_argument_with_train(self, *args, **kwargs):
    if kwargs.get("choices") == ["validation", "test"]:
        kwargs["choices"] = ["validation", "test", "train"]
    return original_add_argument(self, *args, **kwargs)


if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = [script] + sys.argv[2:]
    argparse.ArgumentParser.add_argument = add_argument_with_train
    runpy.run_path(script, run_name="__main__")
