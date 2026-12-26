"""The search and one listing, as an external MCP client reads them: a closed request in, fields and numbers out.

Plain code, covered by unit tests. No model, no network and no MCP here: mcp_search_server.py makes tools of
search_listings and get_listing, and this file never loads the MCP SDK, the model client, the agent or the
embedding model.

The reader of an answer is a model we do not run (an MCP client such as Claude Desktop). It chooses the tool
and fills the request by itself, so:

- The request is one closed model (SearchRequest). A field it does not name is refused, never dropped: a
  requirement that was spelled wrong must not vanish in silence.
- The request becomes schemas.Criteria and is searched by search.search, the same code the agent searches
  with. Nothing is relaxed here. Nothing found is not an error: the answer then holds the funnel, which
  says how many listings each requirement removed.
- Every amount is a structured field of the listing or a value of costs.total_monthly_cost. No number is read
  from the text of a listing, and nothing is rounded, so the rent and the costs add up to the total.
- The answer of the search holds no free text of a listing: not its description, and not its own wording
  of a cost. A neighborhood and a street are sent only when they are names of data/locations.json.
- The answer of get_listing holds what the advertiser wrote in one place only, under the key advertiser_text:
  the description, and the listing's own wording of a cost. Next to the numbers sit only words of closed lists
  that code sets (a status, a note of costs.py, a source, the kind of a conflict). The quote the extractor
  chose (TextCosts.evidence) is not returned, and neither are the coordinates: nothing here measures a distance.
- A cost inside the total that the listing does not state (status "unknown") adds nothing to the total, and
  the cost code does not call the total incomplete for it (costs.py; Noa, 2026-12-10). The search therefore
  counts such a listing as a sure match under a ceiling. Both answers name these costs (unstated_costs), so
  the reader sees them; the classification itself is not changed here (an open decision of Noa's).
- A refusal is a reason of a closed list (REFUSALS). The one refusal that says more lists the neighborhoods
  of our own locations file; the words of the request are never sent back.
- Listings whose ids cannot name them (an id that is not of the pattern, or one id twice) are not served at
  all: check_listings raises ListingsNotUsable, an error of its own, before anything is searched or answered.
- The preference is the only free text of the request. It goes to the similarity function, which is given
  from outside (the server builds it over the local embedding model), and changes the order only. It must
  hold a Hebrew letter: the index is of Hebrew sentences, and only Hebrew queries were measured against it
  (step 2.2); a query in another language was never measured.

The three numbers below are our decisions, not measurements (Noa approved them, 2026-12-22).
"""

import re
from datetime import date
from typing import Annotated, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from costs import COST_RULES, LEASE_MONTHS, NOTE_UNKNOWN, CostBreakdown, CostLine, monthly_figure, total_monthly_cost
from explain import MAX_LISTINGS
from locations import KnownLocations, check_location
from schemas import (
    ApartmentDetails,
    BudgetIncludes,
    City,
    CostItem,
    CostSource,
    Criteria,
    Entry,
    FeatureName,
    Features,
    IngestedListing,
    Terms,
)
from search import Found, Similarity, budget_costs, search
from visit_event import LISTING_ID_PATTERN

# How many listings an answer holds when the request does not say: the number of cards the agent shows.
DEFAULT_LIMIT = MAX_LISTINGS
# The most listings one answer may hold: a list a person can still read, and an answer that stays small.
MAX_LIMIT = 10
# The longest preference: it is a few words about the apartment, not a message (the agent reads up to 1,000).
MAX_PREFERENCE_CHARS = 200

# Why a request is refused. A closed list: a refusal is never free text.
PLACE_NOT_IN_DATA = "place_not_in_data"  # a neighborhood that is not in data/locations.json
ROOMS_RANGE_UPSIDE_DOWN = "rooms_range_upside_down"
PREFERENCE_NOT_HEBREW = "preference_not_hebrew"
LISTING_NOT_FOUND = "listing_not_found"
LISTING_NOT_ACTIVE = "listing_not_active"
REFUSALS = (PLACE_NOT_IN_DATA, ROOMS_RANGE_UPSIDE_DOWN, PREFERENCE_NOT_HEBREW, LISTING_NOT_FOUND, LISTING_NOT_ACTIVE)

_HEBREW_LETTER = re.compile("[א-ת]")

# The name of a hard requirement, as search.requirements builds it: "rooms_min", "must_have:elevator".
# The pattern is in the schema a client reads, so no other text can sit in these fields.
REQUIREMENT_PATTERN = r"^[a-z_]+(?::[a-z_]+)?$"
Requirement = Annotated[str, Field(pattern=REQUIREMENT_PATTERN)]

# The closed lists of the cost code, as types of the answer. A test compares each with its source.
CostName = Literal["vaad", "arnona", "parking", "broker_fee"]  # costs.COST_RULES
CostStatus = Literal["included", "extra", "none", "unknown"]  # schemas.CostItem.status
CostNote = Literal[  # the NOTE_ constants of costs.py: what the code did with a cost
    "included_in_rent", "no_such_cost", "unknown", "added_to_total", "added_to_total_estimated",
    "extra_but_amount_missing", "shown_separately",
]
ConflictKind = Literal["amount", "status", "advertiser"]  # schemas.CostConflict.kind

# The renter's free words in, a similarity function for the search out.
SimilarityFor = Callable[[str], Similarity]


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchRequest(_Closed):
    """What to search for. Every field is optional: a field that is left out is not checked."""

    cities: list[City] = Field([], description="Any of these cities. Empty = any city.")
    neighborhoods: list[str] = Field(
        [],
        description=(
            "Any of these neighborhoods, in Hebrew, written exactly as in the data. Empty = any neighborhood. "
            "A name that is not in the data is refused, and the refusal lists the known names."
        ),
    )
    rooms_min: Optional[float] = Field(
        None, ge=1, le=10, multiple_of=0.5, description="The smallest number of rooms, in half steps (2.5 is valid)."
    )
    rooms_max: Optional[float] = Field(
        None, ge=1, le=10, multiple_of=0.5, description="The largest number of rooms, in half steps."
    )
    max_total_monthly: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "The ceiling, in ILS per month. It is compared with the total monthly cost (the rent plus the costs "
            "that the answer names in total_holds), not with the rent alone."
        ),
    )
    budget_includes: Optional[BudgetIncludes] = Field(
        None,
        description=(
            "What the user said the ceiling covers besides the rent: rent_only, vaad (the building fee), arnona "
            "(the municipal tax) or vaad_and_arnona. Leave it out when the user did not say: the building fee is "
            f"then counted and the municipal tax is not. A paid parking spot and a broker fee (spread over {LEASE_MONTHS} "
            "months) are counted in every case."
        ),
    )
    min_area_sqm: Optional[int] = Field(None, ge=1, description="The smallest area, in square meters.")
    entry_by: Optional[date] = Field(
        None,
        description=(
            "The user must be able to move in on or before this date (YYYY-MM-DD). A listing that does not state "
            "its entry date is kept, and named as open. A listing with a later date that says the date is flexible "
            "is also kept, and named as open."
        ),
    )
    must_have: list[FeatureName] = Field(
        [],
        description=(
            "Features the listing must have. A listing that says it lacks one is removed; a listing that does not "
            "say is kept, and named as open."
        ),
    )
    nice_to_have: list[FeatureName] = Field(
        [], description="Features the user prefers. They change the order of the list, never the list."
    )
    preference: Optional[str] = Field(
        None,
        max_length=MAX_PREFERENCE_CHARS,
        description=(
            "A few words in Hebrew for what no field covers. The texts of the listings are in Hebrew and the "
            "similarity was measured with Hebrew queries only, so write it in Hebrew. It is a weak signal that "
            f"changes the order only and never filters. At most {MAX_PREFERENCE_CHARS} characters."
        ),
    )
    limit: int = Field(
        DEFAULT_LIMIT, ge=1, le=MAX_LIMIT, description="How many listings to return, from the top of the ranked list."
    )


class ListingSummary(_Closed):
    """One listing found: structured fields, amounts computed in code, and what the search decided about it."""

    listing_id: str = Field(pattern=LISTING_ID_PATTERN)
    city: City
    neighborhood: Optional[str]  # None = the listing's address is not in the locations file
    street: Optional[str]
    rooms: float
    area_sqm: int
    floor: int
    entry_date: Optional[date]  # None = the listing does not state it
    rent_monthly: int  # the field
    compared_total: float  # costs.total_monthly_cost, for what the budget covers: what the ceiling was compared with
    total_complete: bool  # False = a cost inside the total is charged but has no amount: the total is a lower bound
    missing_costs: list[CostName]  # those costs
    # Costs inside the total that the listing does not state: each added 0, and the total is not incomplete for it.
    unstated_costs: list[CostName]
    open_requirements: list[Requirement]  # hard requirements the listing does not answer; empty = it meets all for sure
    met_preferences: list[FeatureName]
    rules_score: float  # the share of the preferences the listing meets, 0 to 1
    similarity: Optional[float]  # the cosine similarity to the preference; None = no preference was given
    rank_score: float  # what the order was decided by


class FunnelStep(_Closed):
    """How much one hard requirement cut the list (search.FunnelRow)."""

    requirement: Requirement
    remaining: int  # listings that meet every requirement up to this one, for sure
    remaining_unknown: int  # not ruled out up to this one, but leaving something open
    added_without_it: int  # listings that only this requirement rules out
    removed_alone: int  # listings of the whole pool that this requirement rules out


class SearchAnswer(_Closed):
    """What the search found. No free text of a listing is in it."""

    pool: int  # active listings, before any requirement
    sure_matches: int  # listings that meet every requirement for sure; all of them, not only those returned
    open_matches: int  # listings not ruled out that leave a requirement open
    preference_used: bool = Field(
        description=(
            "True = a preference was given and accepted. It does not say that the preference changed the order."
        )
    )
    total_holds: list[CostName]  # the costs inside compared_total, next to the rent
    funnel: list[FunnelStep]  # one step per hard requirement of the request, in the order of the search
    listings: list[ListingSummary]  # ranked, at most `limit` of them


class Place(_Closed):
    """Where a listing is. No coordinates: nothing here measures a distance."""

    city: City
    neighborhood: Optional[str]  # None = the listing's address is not in the locations file
    street: Optional[str]


class ConflictSides(_Closed):
    """Two sources that disagree about one cost: what each says, as a status and a monthly figure of costs.py.

    The wording of each side is not here: it is free text of the listing.
    """

    kind: ConflictKind
    field_status: CostStatus  # what the structured field says
    field_monthly: Optional[float]  # None = the field does not say "extra", or gives no amount
    text_status: CostStatus  # what the extractor read in the text, at ingest
    text_monthly: Optional[float]


class CostDetail(_Closed):
    """One cost of a listing: a line of costs.total_monthly_cost, and where the merged value came from."""

    status: CostStatus
    monthly: Optional[float]  # the monthly figure when it is known, also when it is outside the total
    added_to_total: float
    note: CostNote  # what the code did with the cost; never words of the listing
    source: CostSource
    conflict: Optional[ConflictSides]  # None = the sources do not disagree


class CostDetails(_Closed):
    """The monthly cost of a listing, as costs.total_monthly_cost computes it with its default rules."""

    rent_monthly: int  # the field
    total_monthly: float  # the rent and what each cost added; nothing is rounded
    total_complete: bool  # False = a cost inside the total is charged but has no amount: the total is a lower bound
    missing_costs: list[CostName]  # those costs
    # Costs inside the total that the listing does not state: each added 0, and the total is not incomplete for it.
    unstated_costs: list[CostName]
    total_holds: list[CostName]  # the costs inside the total, next to the rent; also one that added nothing
    vaad: CostDetail
    arnona: CostDetail
    parking: CostDetail
    broker_fee: CostDetail


class AdvertiserText(_Closed):
    """What the advertiser wrote, as written and unchecked. The only free text of a listing in any answer."""

    text: str  # the description of the listing
    cost_wordings: dict[CostName, str]  # the listing's own words about the size of a cost, where it has such words


class ListingDetails(_Closed):
    """One active listing: its structured fields, its costs computed in code, and the advertiser's text apart."""

    listing_id: str = Field(pattern=LISTING_ID_PATTERN)
    place: Place
    details: ApartmentDetails
    features: Features
    entry: Entry
    terms: Terms
    advertiser_type: Literal["private", "broker_office"]
    created_at: date
    costs: CostDetails
    advertiser_text: AdvertiserText


class Refused(Exception):
    """A request to a tool that is not answered, with a reason of the closed list. detail is built in code, from our own data."""

    def __init__(self, reason: str, detail: Optional[str] = None):
        if reason not in REFUSALS:
            raise ValueError(f"unknown refusal: {reason!r}; expected one of {REFUSALS}")
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.reason = reason


class ListingsNotUsable(Exception):
    """The listings cannot be served: an id that is not of the pattern, or one id twice.

    A fault of our data, not of a request, so it is not a refusal. The message is built in code and
    holds no id: an id that is not of the pattern may be any text.
    """


def check_listings(listings: list[IngestedListing]) -> None:
    """Raise ListingsNotUsable unless every id is of the pattern and names one listing."""
    ids = [listing.listing_id for listing in listings]
    bad = sum(not re.fullmatch(LISTING_ID_PATTERN, listing_id) for listing_id in ids)
    if bad:
        raise ListingsNotUsable(f"{bad} of {len(ids)} listings have an id that is not of the pattern {LISTING_ID_PATTERN}")
    repeated = len(ids) - len(set(ids))
    if repeated:
        raise ListingsNotUsable(f"{repeated} of {len(ids)} listings repeat the id of another listing")


def known_neighborhoods(locations: KnownLocations) -> str:
    """The neighborhoods of the locations file, city by city, for a refusal. Nothing of the request is in it."""
    return "; ".join(f"{city}: {', '.join(neighborhoods)}" for city, neighborhoods in locations.items())


def to_criteria(request: SearchRequest, locations: KnownLocations) -> Criteria:
    """What the search reads. A request that cannot be searched as given is refused, never repaired."""
    known = {neighborhood for neighborhoods in locations.values() for neighborhood in neighborhoods}
    if any(name not in known for name in request.neighborhoods):
        raise Refused(PLACE_NOT_IN_DATA, f"the neighborhoods of the data are {known_neighborhoods(locations)}")
    if request.rooms_min is not None and request.rooms_max is not None and request.rooms_min > request.rooms_max:
        raise Refused(ROOMS_RANGE_UPSIDE_DOWN)
    preference = (request.preference or "").strip() or None
    if preference is not None and not _HEBREW_LETTER.search(preference):
        raise Refused(PREFERENCE_NOT_HEBREW)
    return Criteria(
        cities=list(dict.fromkeys(request.cities)),
        neighborhoods=list(dict.fromkeys(request.neighborhoods)),
        rooms_min=request.rooms_min,
        rooms_max=request.rooms_max,
        max_total_monthly=request.max_total_monthly,
        budget_includes=request.budget_includes,
        min_area_sqm=request.min_area_sqm,
        entry_by=request.entry_by,
        must_have=list(dict.fromkeys(request.must_have)),
        nice_to_have=list(dict.fromkeys(request.nice_to_have)),
        free_text=preference,
    )


def costs_in_total(criteria: Criteria) -> list[str]:
    """The costs that are inside the compared total for this budget, in the order of costs.COST_RULES.

    The same rule as costs.total_monthly_cost applies to each cost; a unit test holds the two together.
    """
    also_include, exclude = budget_costs(criteria)
    return [
        name for name, rule in COST_RULES.items() if (rule["in_total"] or name in also_include) and name not in exclude
    ]


def unstated_costs(breakdown: CostBreakdown, in_total: list[str]) -> list[str]:
    """The costs inside the total that the listing does not state: it is not known whether they are charged.

    By the note of the cost code alone (costs.NOTE_UNKNOWN), with no rule of its own: the cost of parking is
    named also on a listing with no parking spot. Such a cost added nothing to the total, and the cost code
    does not call the total incomplete for it.
    """
    return [name for name in in_total if breakdown.lines[name].note == NOTE_UNKNOWN]


def known_place(listing: IngestedListing, locations: KnownLocations) -> tuple[Optional[str], Optional[str]]:
    """The neighborhood and the street of a listing, only when they are names of the locations file."""
    try:
        check_location(listing.location, locations)
    except ValueError:
        return None, None  # not names of our file: they are not sent
    return listing.location.neighborhood, listing.location.street


def summary(found: Found, locations: KnownLocations, in_total: list[str]) -> ListingSummary:
    """One found listing as the answer holds it. Fields and computed values only.

    in_total names the costs inside the compared total of this search (costs_in_total)."""
    listing = found.listing
    neighborhood, street = known_place(listing, locations)
    return ListingSummary(
        listing_id=listing.listing_id,
        city=listing.location.city,
        neighborhood=neighborhood,
        street=street,
        rooms=listing.details.rooms,
        area_sqm=listing.details.area_sqm,
        floor=listing.details.floor,
        entry_date=listing.entry.entry_date,
        rent_monthly=listing.costs.rent_monthly,
        compared_total=found.breakdown.total,
        total_complete=found.breakdown.complete,
        missing_costs=[cost.name for cost in found.breakdown.missing],
        unstated_costs=unstated_costs(found.breakdown, in_total),
        open_requirements=found.unknown,
        met_preferences=found.met_preferences,
        rules_score=found.score,
        similarity=found.similarity,
        rank_score=found.rank_score,
    )


def search_listings(
    request: SearchRequest, listings: list[IngestedListing], locations: KnownLocations, similarity_for: SimilarityFor
) -> SearchAnswer:
    """Search the listings for this request. Raises Refused; nothing found is an answer, not an error."""
    check_listings(listings)
    criteria = to_criteria(request, locations)
    # The similarity is asked only when a preference was given, and only about the listings that passed.
    similarity = similarity_for(criteria.free_text) if criteria.free_text else None
    result = search(listings, criteria, similarity)
    sure = sum(not found.unknown for found in result.found)
    in_total = costs_in_total(criteria)
    return SearchAnswer(
        pool=result.pool,
        sure_matches=sure,
        open_matches=len(result.found) - sure,
        preference_used=similarity is not None,
        total_holds=in_total,
        funnel=[FunnelStep(**vars(row)) for row in result.funnel],
        listings=[summary(found, locations, in_total) for found in result.found[: request.limit]],
    )


def _side_monthly(name: str, item: CostItem, rent: int) -> Optional[float]:
    """The monthly figure one source gives for a cost, by the rules of costs.py. None unless it says the cost is charged."""
    return monthly_figure(name, item, rent) if item.status == "extra" else None


def _cost_detail(name: str, listing: IngestedListing, line: CostLine) -> CostDetail:
    """One line of the cost code, with the source of the merged value and what each source says when they disagree."""
    conflict = listing.costs.conflicts.get(name)
    rent = listing.costs.rent_monthly
    return CostDetail(
        status=line.status,
        monthly=line.monthly,
        added_to_total=line.added_to_total,
        note=line.note,
        source=listing.costs.sources[name],
        conflict=None
        if conflict is None
        else ConflictSides(
            kind=conflict.kind,
            field_status=conflict.in_field.status,
            field_monthly=_side_monthly(name, conflict.in_field, rent),
            text_status=conflict.in_text.status,
            text_monthly=_side_monthly(name, conflict.in_text, rent),
        ),
    )


def get_listing(listing_id: str, listings: list[IngestedListing], locations: KnownLocations) -> ListingDetails:
    """One active listing by its id. Raises Refused for an id that names no listing, and for an archived listing."""
    check_listings(listings)
    listing = next((listing for listing in listings if listing.listing_id == listing_id), None)
    if listing is None:
        raise Refused(LISTING_NOT_FOUND)
    if listing.publication.status != "active":
        raise Refused(LISTING_NOT_ACTIVE)

    breakdown = total_monthly_cost(listing.costs)  # the default rules: no budget is asked about here
    in_total = costs_in_total(Criteria())
    neighborhood, street = known_place(listing, locations)
    wordings = {name: getattr(listing.costs, name).wording for name in COST_RULES}
    return ListingDetails(
        listing_id=listing.listing_id,
        place=Place(city=listing.location.city, neighborhood=neighborhood, street=street),
        details=listing.details,
        features=listing.features,
        entry=listing.entry,
        terms=listing.terms,
        advertiser_type=listing.publication.advertiser_type,
        created_at=listing.publication.created_at,
        costs=CostDetails(
            rent_monthly=listing.costs.rent_monthly,
            total_monthly=breakdown.total,
            total_complete=breakdown.complete,
            missing_costs=[cost.name for cost in breakdown.missing],
            unstated_costs=unstated_costs(breakdown, in_total),
            total_holds=in_total,
            **{name: _cost_detail(name, listing, line) for name, line in breakdown.lines.items()},
        ),
        # Everything the advertiser wrote goes here and nowhere else.
        advertiser_text=AdvertiserText(
            text=listing.owner_description,
            cost_wordings={name: wording for name, wording in wordings.items() if wording},
        ),
    )
