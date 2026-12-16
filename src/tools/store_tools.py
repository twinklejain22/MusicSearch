import json
import logging

from langchain_core.tools import tool

from src.database.db import run_query_safe

log = logging.getLogger(__name__)


# ---------- helpers ----------

def _safe_int(value, label: str) -> int:
    """Convert to int or raise a clear error (used for all numeric inputs)."""
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        raise ValueError(f"Invalid {label}: {value}. Please provide a numeric value.")


def _msg(text: str) -> str:
    return json.dumps({"message": text})


def _err(text: str) -> str:
    return json.dumps({"error": text})


def _like(value) -> str:
    # The % wildcards go into the BOUND parameter, never into the SQL string.
    return f"%{str(value).strip()}%"


def _rows(sql: str, params: dict) -> list:
    log.info("DB query with params=%s", params)
    return json.loads(run_query_safe(sql, params))


# ---------- music catalog tools ----------

@tool
def get_albums_by_artist(artist: str) -> str:
    """Find albums by artist name (partial match). Returns album titles and artist."""
    if not str(artist).strip():
        return _err("Please provide an artist name.")
    rows = _rows(
        """SELECT Album.AlbumId, Album.Title, Artist.Name AS Artist
           FROM Album JOIN Artist ON Album.ArtistId = Artist.ArtistId
           WHERE Artist.Name LIKE :p
           ORDER BY Artist.Name, Album.Title""",
        {"p": _like(artist)},
    )
    if not rows:
        return _msg(f"No albums found for artist: {artist}")
    return json.dumps({"count": len(rows), "albums": rows})


@tool
def get_tracks_by_artist(artist: str) -> str:
    """Find tracks by artist name (partial match). Returns the total track count
    and a sample of up to 20 tracks."""
    if not str(artist).strip():
        return _err("Please provide an artist name.")
    p = {"p": _like(artist)}
    total = _rows(
        """SELECT COUNT(*) AS n
           FROM Track
           JOIN Album ON Track.AlbumId = Album.AlbumId
           JOIN Artist ON Album.ArtistId = Artist.ArtistId
           WHERE Artist.Name LIKE :p""",
        p,
    )[0]["n"]
    if total == 0:
        return _msg(f"No tracks found for artist: {artist}")
    sample = _rows(
        """SELECT Track.TrackId, Track.Name AS Track,
                  Album.Title AS Album, Artist.Name AS Artist
           FROM Track
           JOIN Album ON Track.AlbumId = Album.AlbumId
           JOIN Artist ON Album.ArtistId = Artist.ArtistId
           WHERE Artist.Name LIKE :p
           ORDER BY Artist.Name, Track.TrackId
           LIMIT 20""",
        p,
    )
    return json.dumps({"total_tracks": total, "shown": len(sample), "tracks": sample})


@tool
def get_songs_by_genre(genre: str) -> str:
    """Browse songs by genre. Returns one representative track per artist
    (up to 10 artists) plus the total number of artists in that genre."""
    if not str(genre).strip():
        return _err("Please provide a genre.")
    p = {"p": _like(genre)}
    total_artists = _rows(
        """SELECT COUNT(DISTINCT Album.ArtistId) AS n
           FROM Track
           JOIN Genre ON Track.GenreId = Genre.GenreId
           JOIN Album ON Track.AlbumId = Album.AlbumId
           WHERE Genre.Name LIKE :p""",
        p,
    )[0]["n"]
    if total_artists == 0:
        return _msg(f"No songs found for genre: {genre}")
    sample = _rows(
        """SELECT TrackId, Track, Artist, Genre FROM (
               SELECT Track.TrackId, Track.Name AS Track, Artist.Name AS Artist,
                      Genre.Name AS Genre,
                      ROW_NUMBER() OVER (PARTITION BY Artist.ArtistId
                                         ORDER BY Track.TrackId) AS rn
               FROM Track
               JOIN Genre ON Track.GenreId = Genre.GenreId
               JOIN Album ON Track.AlbumId = Album.AlbumId
               JOIN Artist ON Album.ArtistId = Artist.ArtistId
               WHERE Genre.Name LIKE :p
           )
           WHERE rn = 1
           ORDER BY TrackId
           LIMIT 10""",
        p,
    )
    return json.dumps(
        {"total_artists": total_artists, "shown": len(sample), "tracks": sample}
    )


@tool
def search_songs_by_title(title: str) -> str:
    """Search songs by title (partial match). Returns the total number of
    matches and up to 10 of them."""
    if not str(title).strip():
        return _err("Please provide a song title.")
    p = {"p": _like(title)}
    total = _rows("SELECT COUNT(*) AS n FROM Track WHERE Name LIKE :p", p)[0]["n"]
    if total == 0:
        return _msg(f"No songs found with title: {title}")
    rows = _rows(
        """SELECT Track.TrackId, Track.Name AS Track, Album.Title AS Album,
                  Artist.Name AS Artist
           FROM Track
           LEFT JOIN Album ON Track.AlbumId = Album.AlbumId
           LEFT JOIN Artist ON Album.ArtistId = Artist.ArtistId
           WHERE Track.Name LIKE :p
           ORDER BY Track.TrackId
           LIMIT 10""",
        p,
    )
    return json.dumps({"total_matches": total, "shown": len(rows), "tracks": rows})


@tool
def get_track_details(track_id: str) -> str:
    """Get full details for one track by its numeric track ID."""
    try:
        tid = _safe_int(track_id, "track ID")
    except ValueError as e:
        return _err(str(e))
    rows = _rows(
        """SELECT Track.TrackId, Track.Name AS Track, Album.Title AS Album,
                  Artist.Name AS Artist, Genre.Name AS Genre,
                  MediaType.Name AS MediaType, Track.Composer,
                  Track.Milliseconds, Track.Bytes, Track.UnitPrice
           FROM Track
           LEFT JOIN Album ON Track.AlbumId = Album.AlbumId
           LEFT JOIN Artist ON Album.ArtistId = Artist.ArtistId
           LEFT JOIN Genre ON Track.GenreId = Genre.GenreId
           JOIN MediaType ON Track.MediaTypeId = MediaType.MediaTypeId
           WHERE Track.TrackId = :tid""",
        {"tid": tid},
    )
    if not rows:
        return _msg(f"No track found with ID: {tid}")
    return json.dumps(rows[0])


# ---------- invoice tools ----------

@tool
def get_invoices_by_customer_sorted_by_date(customer_id: str) -> str:
    """Get all invoices for a verified customer ID, most recent first."""
    try:
        cid = _safe_int(customer_id, "customer ID")
    except ValueError as e:
        return _err(str(e))
    rows = _rows(
        """SELECT InvoiceId, InvoiceDate, BillingCity, BillingCountry, Total
           FROM Invoice
           WHERE CustomerId = :cid
           ORDER BY InvoiceDate DESC, InvoiceId DESC""",
        {"cid": cid},
    )
    if not rows:
        return _msg(f"No invoices found for customer ID: {cid}")
    return json.dumps({"count": len(rows), "invoices": rows})


@tool
def get_tracks_by_price(customer_id: str) -> str:
    """Get every track a verified customer has purchased, highest unit price first.
    Each row is one purchased track, not a full invoice."""
    try:
        cid = _safe_int(customer_id, "customer ID")
    except ValueError as e:
        return _err(str(e))
    rows = _rows(
        """SELECT Track.Name AS Track, Artist.Name AS Artist,
                  InvoiceLine.UnitPrice, Invoice.InvoiceId, Invoice.InvoiceDate
           FROM InvoiceLine
           JOIN Invoice ON InvoiceLine.InvoiceId = Invoice.InvoiceId
           JOIN Track ON InvoiceLine.TrackId = Track.TrackId
           LEFT JOIN Album ON Track.AlbumId = Album.AlbumId
           LEFT JOIN Artist ON Album.ArtistId = Artist.ArtistId
           WHERE Invoice.CustomerId = :cid
           ORDER BY InvoiceLine.UnitPrice DESC, InvoiceLine.InvoiceLineId""",
        {"cid": cid},
    )
    if not rows:
        return _msg(f"No purchased tracks found for customer ID: {cid}")
    return json.dumps({"count": len(rows), "tracks": rows})


@tool
def get_employee_by_invoice(customer_id: str, invoice_id: str) -> str:
    """Find the support representative for a specific invoice that belongs to
    the verified customer."""
    try:
        cid = _safe_int(customer_id, "customer ID")
        iid = _safe_int(invoice_id, "invoice ID")
    except ValueError as e:
        return _err(str(e))
    rows = _rows(
        """SELECT Employee.EmployeeId, Employee.FirstName, Employee.LastName,
                  Employee.Title, Employee.Email, Employee.Phone
           FROM Invoice
           JOIN Customer ON Invoice.CustomerId = Customer.CustomerId
           JOIN Employee ON Customer.SupportRepId = Employee.EmployeeId
           WHERE Invoice.InvoiceId = :iid AND Invoice.CustomerId = :cid""",
        {"iid": iid, "cid": cid},
    )
    if not rows:
        return _msg(f"No invoice {iid} found for customer {cid}, or no support rep assigned.")
    return json.dumps(rows[0])


@tool
def get_invoice_line_items(customer_id: str, invoice_id: str) -> str:
    """Get the tracks purchased on a specific invoice that belongs to the
    verified customer."""
    try:
        cid = _safe_int(customer_id, "customer ID")
        iid = _safe_int(invoice_id, "invoice ID")
    except ValueError as e:
        return _err(str(e))
    rows = _rows(
        """SELECT InvoiceLine.InvoiceLineId, Track.Name AS Track,
                  Artist.Name AS Artist, InvoiceLine.UnitPrice, InvoiceLine.Quantity
           FROM InvoiceLine
           JOIN Invoice ON InvoiceLine.InvoiceId = Invoice.InvoiceId
           JOIN Track ON InvoiceLine.TrackId = Track.TrackId
           LEFT JOIN Album ON Track.AlbumId = Album.AlbumId
           LEFT JOIN Artist ON Album.ArtistId = Artist.ArtistId
           WHERE InvoiceLine.InvoiceId = :iid AND Invoice.CustomerId = :cid
           ORDER BY InvoiceLine.InvoiceLineId""",
        {"iid": iid, "cid": cid},
    )
    if not rows:
        return _msg(f"No line items found for invoice {iid} and customer {cid}.")
    return json.dumps({"count": len(rows), "items": rows})


MUSIC_TOOLS = [
    get_albums_by_artist,
    get_tracks_by_artist,
    get_songs_by_genre,
    search_songs_by_title,
    get_track_details,
]

INVOICE_TOOLS = [
    get_invoices_by_customer_sorted_by_date,
    get_tracks_by_price,
    get_employee_by_invoice,
    get_invoice_line_items,
]