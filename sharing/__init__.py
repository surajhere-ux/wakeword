"""Data sharing between contributors.

A ``.pepperpack`` is an ordinary ZIP holding recorded clips plus a manifest.
Someone records on their own machine, exports a pack, sends you the file, and
you import it -- their clips join yours in one training pool. Nobody but the
owner ever needs to train.
"""

from sharing.packager import (
    PACK_SUFFIX,
    SCHEMA_VERSION,
    PackError,
    export_pack,
    import_pack,
    inspect_pack,
)

__all__ = [
    "PACK_SUFFIX",
    "PackError",
    "SCHEMA_VERSION",
    "export_pack",
    "import_pack",
    "inspect_pack",
]
