"""Поиск по справочнику движка: python -m кисть.справка <слово> [слово …].

Печатает строки `СПРАВОЧНИК.md`, где есть все слова (без учёта регистра), с заголовком раздела над ними.
Без слов — список разделов."""
import os
import sys

REFERENCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'REFERENCE.md')


def find(words, path=REFERENCE):
    """Список (раздел, строка) со всеми словами; без слов — заголовки разделов."""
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
        print(f'нет в справочнике: {" ".join(words)}')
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
