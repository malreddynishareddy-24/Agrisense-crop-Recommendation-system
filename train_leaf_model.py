import argparse
import json

from app import train_leaf_model


def main():
    parser = argparse.ArgumentParser(description='Train the AgriSense leaf disease classifier.')
    parser.add_argument('--force', action='store_true', help='Retrain even if a saved bundle already exists.')
    args = parser.parse_args()

    bundle = train_leaf_model(force=args.force)
    print(json.dumps(bundle.get('meta', {}), indent=2))


if __name__ == '__main__':
    main()
