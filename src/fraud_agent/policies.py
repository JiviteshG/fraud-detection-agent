"""Illustrative internal policies, written for this project. They are not legal or AML guidance."""

POLICIES = [
    (
        "POL-1",
        "New device",
        "A purchase from a device the customer has never used needs a second signal, such as an "
        "unusual amount or a foreign country, before a block is recommended.",
    ),
    (
        "POL-2",
        "Foreign country",
        "A purchase outside the home country is not suspicious alone because customers travel. "
        "Treat it as a risk signal when the device is also new.",
    ),
    (
        "POL-3",
        "Rapid purchases",
        "Several purchases within one hour can mean card testing. Review the velocity of the "
        "account, including small amounts, before clearing it.",
    ),
    (
        "POL-4",
        "Unusual amount",
        "An amount far above the customer's normal spending must be reviewed by an analyst, "
        "who should compare it with recent history.",
    ),
    (
        "POL-5",
        "High risk category",
        "Gift cards, crypto and electronics are easy to resell and carry a higher fraud risk.",
    ),
    (
        "POL-6",
        "Blocking a card",
        "A card is blocked only after a named analyst approves it. Record who approved it and why.",
    ),
]
