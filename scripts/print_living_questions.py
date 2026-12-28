#!/usr/bin/env python3
"""打印所有巡查共用的终局考题与回答格式。本入口不接收场次。"""

import argparse
import json

from embodied_navigation.simulation.street.living.questionnaire import questionnaire


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(questionnaire(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
