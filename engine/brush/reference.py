"""Search the engine reference: python -m brush.reference <word> [word …].

Prints the lines of `REFERENCE.md` that hold every word (case-insensitive), with the section heading above them.
With no words — the list of sections."""
import os
import sys

REFERENCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'REFERENCE.md')


def find(words, path=REFERENCE):
    """List of (section, line) for every line with all the words; with no words — the section headings."""
    words = [with_.lower() for with_ in words]
    section, response = '', []
    with open(path, encoding='utf-8') as f_:
        for line in f_:
            line = line.rstrip('\n')
            if line.startswith('#'):
                section = line.lstrip('# ').strip()
                if not words:
                    response.append((section, line))
                    continue
            if words and line.strip() and all(with_ in line.lower() for with_ in words):
                response.append((section, line))
    return response


def main(argv=None):
    words = sys.argv[1:] if argv is None else argv
    found = find(words)
    if not found:
        print(f'not in the reference: {" ".join(words)}')
        return 1
    was = None
    for section, line in found:
        if words and section != was:
            print(f'\n## {section}')
            was = section
        print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
