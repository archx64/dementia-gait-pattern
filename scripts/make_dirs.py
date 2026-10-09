import os

PARENT_DIR = 'synchronized_meeting_back'


def main():
    for i in range(17):
        os.makedirs(os.path.join(PARENT_DIR, f'p{i+1}'), exist_ok=True)


if __name__ == '__main__':
    main()