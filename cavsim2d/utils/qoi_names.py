"""Names of the quantities of interest, and reading a result by a short name.

Every result dict keys its numbers by a name that carries the unit: ``'R/Q [Ohm]'``,
``'Epk/Eacc []'``, ``'|k_loss| [V/pC]'``. Those are the canonical names: tables show
them and the result files store them. To read a quantity, the name without its unit
is enough (``'R/Q'``, ``'Epk/Eacc'``, ``'k_loss'``), in any letter case (``'r/q'``),
and a few common short forms are understood as well (:data:`ALIASES`: ``'f'``,
``'epk'`` for Epk/Eacc, the old attribute names ``'R_Q'`` and ``'k_cc'``, ...).

A unit, when one is given, must be the stored one, so ``'freq [GHz]'`` is refused
instead of being read in MHz. A name that matches no key, or several, raises
:class:`QOIKeyError` naming the closest keys.

The lookup tries, in order, and the first step that matches decides:

1. the name exactly as stored;
2. the name without its unit, in the same letter case;
3. a short form from :data:`ALIASES`;
4. the name without its unit, in any letter case.
"""
import difflib
import re

__all__ = ['ALIASES', 'FIGURES_OF_MERIT', 'QOIDict', 'QOIKeyError', 'find', 'resolve',
           'resolve_many', 'split_unit']

#: The eigenmode figures of merit a design is judged by, in the order tables list
#: them: field flatness beside frequency and R/Q.
FIGURES_OF_MERIT = ('freq [MHz]', 'R/Q [Ohm]', 'ff [%]', 'G [Ohm]', 'GR/Q [Ohm^2]',
                    'Epk/Eacc []', 'Bpk/Eacc [mT/MV/m]', 'kcc [%]', 'Q []', 'Rsh [MOhm]')

#: Short forms, in lower case without spaces or absolute-value bars, and the name
#: (without its unit) each stands for. ``'epk'`` and ``'bpk'`` are the normalised
#: peak fields e_pk = Epk/Eacc and b_pk = Bpk/Eacc of the SRF literature; ``'Epk'``
#: itself is the peak field, ``'Epk [MV/m]'``, wherever the results hold it.
ALIASES = {
    'f': 'freq', 'frequency': 'freq',
    'rq': 'R/Q', 'r_q': 'R/Q', 'roq': 'R/Q',
    'grq': 'GR/Q', 'gr_q': 'GR/Q', 'g*r/q': 'GR/Q', 'g.r/q': 'GR/Q',
    'epk': 'Epk/Eacc', 'e_pk': 'Epk/Eacc', 'epk_eacc': 'Epk/Eacc',
    'bpk': 'Bpk/Eacc', 'b_pk': 'Bpk/Eacc', 'bpk_eacc': 'Bpk/Eacc',
    'k_cc': 'kcc', 'flatness': 'ff', 'fieldflatness': 'ff', 'field_flatness': 'ff',
    'kloss': 'k_loss', 'kkick': 'k_kick', 'kfm': 'k_FM', 'phom': 'P_HOM',
}

_UNIT = re.compile(r'\s*\[([^\[\]]*)\]\s*$')


class QOIKeyError(KeyError):
    """A quantity name that matches no key of a result, or more than one."""

    def __str__(self):
        # KeyError quotes its message; this one is a sentence.
        return str(self.args[0]) if self.args else ''


def split_unit(name):
    """``'Bpk/Eacc [mT/MV/m]'`` -> ``('Bpk/Eacc', 'mT/MV/m')``.

    A name without a bracketed unit gives ``(name, None)``; the empty bracket of a
    dimensionless quantity (``'Q []'``) gives the unit ``''``.
    """
    text = str(name).strip()
    match = _UNIT.search(text)
    if not match:
        return text, None
    return text[:match.start()].strip(), match.group(1).replace(' ', '')


def _fold(bare):
    """A bare name as compared: without spaces or absolute-value bars."""
    return bare.replace('|', '').replace(' ', '')


def _lookup(name, keys):
    """``(key, problem)``: the key *name* reads, or ``None`` and why not."""
    keys = list(keys)
    if name in keys:
        return name, None
    if not isinstance(name, str):
        return None, ('missing', [])
    bare, unit = split_unit(name)
    folded = _fold(bare)
    lower = folded.lower()
    table = []
    for k in keys:
        if isinstance(k, str):
            k_bare, k_unit = split_unit(k)
            table.append((k, _fold(k_bare), k_unit))
    alias = ALIASES.get(lower)
    alias = _fold(alias) if alias else None
    steps = (lambda b: b == folded,
             lambda b: alias is not None and b == alias,
             lambda b: b.lower() == lower,
             lambda b: alias is not None and b.lower() == alias.lower())
    wrong_unit = []
    for matches in steps:
        hits = [(k, u) for k, b, u in table if matches(b)]
        if not hits:
            continue
        if unit is not None:
            same = [k for k, u in hits if u == unit]
            if not same:
                wrong_unit.extend(k for k, _ in hits if k not in wrong_unit)
                continue
            hits = [(k, None) for k in same]
        if len(hits) == 1:
            return hits[0][0], None
        return None, ('ambiguous', [k for k, _ in hits])
    if wrong_unit:
        return None, ('unit', wrong_unit)
    return None, ('missing', [])


def _message(name, keys, problem):
    kind, found = problem
    shown = ', '.join(repr(k) for k in found)
    if kind == 'ambiguous':
        return f"{name!r} matches several quantities: {shown}. Give one of them in full."
    if kind == 'unit':
        return (f"{name!r} does not match the unit of {shown}. Leave the unit out, or "
                f"give the stored one.")
    keys = [k for k in keys if isinstance(k, str)]
    if not keys:
        return f"{name!r}: there are no results to read."
    folded = {}
    for k in keys:
        folded.setdefault(_fold(split_unit(k)[0]).lower(), []).append(k)
    query = _fold(split_unit(str(name))[0]).lower()
    close = [k for f in difflib.get_close_matches(query, list(folded), n=5, cutoff=0.6)
             for k in folded[f]]
    if close:
        return (f"{name!r} is not among these results. Closest: "
                f"{', '.join(repr(k) for k in close)}.")
    return (f"{name!r} is not among these results, which hold: "
            f"{', '.join(repr(k) for k in keys)}.")


def resolve(name, keys):
    """The key of *keys* that *name* reads (see the module notes for the rules).

    Raises :class:`QOIKeyError` when *name* matches no key, several keys, or a key
    in another unit.

    >>> resolve('R/Q', ['freq [MHz]', 'R/Q [Ohm]'])
    'R/Q [Ohm]'
    """
    keys = list(keys)
    key, problem = _lookup(name, keys)
    if problem:
        raise QOIKeyError(_message(name, keys, problem))
    return key


def find(name, keys):
    """Like :func:`resolve`, but ``None`` instead of an error."""
    return _lookup(name, keys)[0]


def resolve_many(names, keys):
    """The keys *names* read, in order and without repeats. A single string is one
    name. Raises :class:`QOIKeyError` for the first name that reads nothing."""
    names = [names] if isinstance(names, str) else list(names)
    keys = list(keys)
    return list(dict.fromkeys(resolve(n, keys) for n in names))


class QOIDict(dict):
    """A result dict that also answers to short names.

    Its keys, iteration, length and JSON form are the canonical names exactly as
    stored. Reading accepts the short names :func:`resolve` understands, so
    ``qois['R/Q']`` is ``qois['R/Q [Ohm]']``, ``qois.get('ff')`` and ``'ff' in qois``
    work the same way, and a name that matches nothing raises a :class:`QOIKeyError`
    that lists the closest names.
    """

    def __missing__(self, key):
        return dict.__getitem__(self, resolve(key, self.keys()))

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        found = find(key, self.keys())
        return default if found is None else dict.__getitem__(self, found)

    def __contains__(self, key):
        return dict.__contains__(self, key) or find(key, self.keys()) is not None
