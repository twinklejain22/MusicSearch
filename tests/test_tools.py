import json

import pytest

from src.database.db import run_query_safe
from src.tools.store_tools import (
    _safe_int,
    get_albums_by_artist,
    get_tracks_by_artist,
    get_songs_by_genre,
    search_songs_by_title,
    get_track_details,
    get_invoices_by_customer_sorted_by_date,
    get_tracks_by_price,
    get_employee_by_invoice,
    get_invoice_line_items,
)


def j(tool_fn, **kwargs):
    """Invoke a tool and parse its output. Fails if the output isn't valid JSON."""
    return json.loads(tool_fn.invoke(kwargs))


def first_invoice_id(customer_id="1"):
    r = j(get_invoices_by_customer_sorted_by_date, customer_id=customer_id)
    return str(r["invoices"][0]["InvoiceId"])


# ---------- helper ----------

def test_safe_int_valid():
    assert _safe_int(" 42 ", "ID") == 42

def test_safe_int_invalid():
    with pytest.raises(ValueError, match="Invalid ID"):
        _safe_int("abc", "ID")


# ---------- albums ----------

def test_albums_found():
    assert j(get_albums_by_artist, artist="AC/DC")["count"] >= 1

def test_albums_not_found():
    r = j(get_albums_by_artist, artist="NonexistentArtistXYZ")
    assert "No albums found" in r["message"]

def test_albums_empty_input():
    assert "error" in j(get_albums_by_artist, artist="  ")


# ---------- tracks by artist ----------

def test_tracks_sample_is_truncated_with_total():
    r = j(get_tracks_by_artist, artist="Iron Maiden")
    assert r["shown"] == 20 and r["total_tracks"] > r["shown"]

def test_tracks_not_found():
    r = j(get_tracks_by_artist, artist="NonexistentArtistXYZ")
    assert "No tracks found" in r["message"]

def test_tracks_sql_injection_is_just_data():
    r = j(get_tracks_by_artist, artist="'; DROP TABLE Artist; --")
    assert "No tracks found" in r["message"]
    assert json.loads(run_query_safe("SELECT COUNT(*) AS n FROM Artist"))[0]["n"] > 0


# ---------- genre ----------

def test_genre_found_and_diverse():
    r = j(get_songs_by_genre, genre="Rock")
    artists = [t["Artist"] for t in r["tracks"]]
    assert r["shown"] == 10
    assert len(set(artists)) == len(artists)

def test_genre_is_deterministic():
    first = get_songs_by_genre.invoke({"genre": "Rock"})
    second = get_songs_by_genre.invoke({"genre": "Rock"})
    assert first == second

def test_genre_not_found():
    r = j(get_songs_by_genre, genre="NoSuchGenreXYZ")
    assert "No songs found" in r["message"]


# ---------- title search ----------

def test_title_found():
    assert j(search_songs_by_title, title="Balls to the Wall")["shown"] >= 1

def test_title_not_found():
    r = j(search_songs_by_title, title="zzzNoSuchSongzzz")
    assert "No songs found" in r["message"]

def test_title_reports_total_when_truncated():
    r = j(search_songs_by_title, title="the")
    assert r["shown"] == 10 and r["total_matches"] > 10


# ---------- track details ----------

def test_track_details_found():
    assert j(get_track_details, track_id="1")["TrackId"] == 1

def test_track_details_not_found():
    assert "No track found" in j(get_track_details, track_id="999999")["message"]

def test_track_details_invalid_input():
    assert "Invalid track ID" in j(get_track_details, track_id="abc")["error"]


# ---------- invoices ----------

def test_invoices_sorted_newest_first():
    r = j(get_invoices_by_customer_sorted_by_date, customer_id="1")
    dates = [i["InvoiceDate"] for i in r["invoices"]]
    assert len(dates) > 1 and dates == sorted(dates, reverse=True)

def test_invoices_not_found():
    r = j(get_invoices_by_customer_sorted_by_date, customer_id="99999")
    assert "No invoices found" in r["message"]

def test_invoices_invalid_customer_id():
    r = j(get_invoices_by_customer_sorted_by_date, customer_id="abc")
    assert "Invalid customer ID" in r["error"]


# ---------- purchased tracks by price ----------

def test_tracks_by_price_sorted_highest_first():
    prices = [t["UnitPrice"] for t in j(get_tracks_by_price, customer_id="1")["tracks"]]
    assert len(prices) > 0 and prices == sorted(prices, reverse=True)

def test_tracks_by_price_not_found():
    r = j(get_tracks_by_price, customer_id="99999")
    assert "No purchased tracks found" in r["message"]


# ---------- support rep by invoice ----------

def test_employee_found():
    r = j(get_employee_by_invoice, customer_id="1", invoice_id=first_invoice_id("1"))
    assert "EmployeeId" in r and "LastName" in r

def test_employee_blocked_for_other_customers_invoice():
    other_invoice = first_invoice_id("2")  # belongs to customer 2
    r = j(get_employee_by_invoice, customer_id="1", invoice_id=other_invoice)
    assert "message" in r and "EmployeeId" not in r

def test_employee_invalid_invoice_id():
    r = j(get_employee_by_invoice, customer_id="1", invoice_id="abc")
    assert "Invalid invoice ID" in r["error"]


# ---------- invoice line items ----------

def test_line_items_found():
    r = j(get_invoice_line_items, customer_id="1", invoice_id=first_invoice_id("1"))
    assert r["count"] >= 1

def test_line_items_not_found():
    r = j(get_invoice_line_items, customer_id="1", invoice_id="999999")
    assert "No line items found" in r["message"]

def test_line_items_blocked_for_other_customers_invoice():
    other_invoice = first_invoice_id("2")
    r = j(get_invoice_line_items, customer_id="1", invoice_id=other_invoice)
    assert "message" in r and "items" not in r

def test_line_items_invalid_customer_id():
    r = j(get_invoice_line_items, customer_id="abc", invoice_id="1")
    assert "Invalid customer ID" in r["error"]