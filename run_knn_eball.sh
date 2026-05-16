#!/bin/bash

set -e

# Change to the script's directory
cd "$(dirname "$0")"

SEED=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)
            if [[ $# -lt 2 ]]; then
                echo "--seed requires a value"
                exit 1
            fi
            SEED="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

python src/main.py --dataset moon --K 900 --seed "$SEED"
python src/main.py --dataset circles --K 900 --seed "$SEED"
python src/main.py --dataset spiral --K 950 --seed "$SEED"
python src/main.py --dataset swissroll2d --K 670 --seed "$SEED"
python src/main.py --dataset scurve2d --K 730 --seed "$SEED"
python src/main.py --dataset clusters --K 770 --seed "$SEED"
python src/main.py --dataset grid --K 1280 --seed "$SEED"
python src/main.py --dataset ring --K 730 --seed "$SEED"
python src/main.py --dataset line --K 1080 --seed "$SEED"
python src/main.py --dataset wave --K 650 --seed "$SEED"
python src/main.py --dataset adult --K 558 --seed "$SEED"
