# Anonymization methodology

## The short version

No data from my internship employer appears anywhere in this repository. Not the entity names,
not the carriers, not the shippers, not a single invoice number, amount, date or person. What
carried over is the *shape* of the problem: that freight invoices arrive with variable document
quality, that approval is a queue with a tail, that express-parcel billing rewards a
lane-by-lane look at cost per kilogram. Everything populating that shape was generated.

## Why not just mask the real data

Masking is weaker than it looks. Replace names with codes and the joint distribution survives; 
volumes, amounts, timing and the correlations between them are all still there, and with a
little outside knowledge a masked record often re-identifies. For a public portfolio that risk
is not worth taking, and the real files additionally contained a named individual's home
address, which no masking scheme should be trusted with.

Generating from scratch removes the question. There is nothing to re-identify because there was
never anything real in the file.

## What was actually reused

**Schema shape.** Column *concepts*, that an encoding record has a received date, an encoded
date, a difficulty rating, a document-quality rating, a line-item count and a query count.
Column names here were rewritten to a consistent `snake_case` convention rather than copied,
and the field set was pruned and extended to suit the analysis.

**Domain mechanics.** Volumetric weight at the 5000 divisor, the 70 kg band split, fuel as a
percentage of base freight, accessorials as discrete coded charges, customs brokerage taking
materially longer to clear than road freight. These are properties of the freight industry, not
of any employer, and they are in any logistics textbook.

**Nothing else.** No values, no names, no counts, no dates, no rates.

## What was invented

| Element | Approach |
|---|---|
| Company | "Meridian Power Systems", a fictional power-systems group with 8 entities across APAC, EMEA and AMER. |
| Carriers | 15 invented names. Deliberately unlike any real forwarder's naming pattern. |
| Analysts and auditors | Invented initial-plus-surname combinations. Not colleagues, not me. |
| Shippers | 20 invented industrial-supplier names. |
| Service areas | Real airport-style city codes (SZX, FRA, ORD). These are public geography, and using invented city codes would have made the lane analysis unreadable without protecting anything. |
| Volumes, amounts, dates | Drawn from parameterised distributions in `src/generate_synthetic_data.py`. |
| Rate card and FX | Illustrative placeholders, flagged as such in the workbooks and marked as blue input cells so no derived figure looks authoritative. |

## How the data was generated

`src/generate_synthetic_data.py`, seeded at 42, reproducible. It is not a random-number dump,
random data produces flat, uninteresting analysis. The generator simulates a small operation:

- **A queue.** Documents arrive at roughly 23 per business day. Each analyst has a finite daily
  capacity. Work is taken FIFO, so when arrivals exceed capacity a backlog forms and clears on
  its own; which is why the encode-lag chart has month-end humps that nobody put there by hand.
- **Learning.** Each analyst has a skill parameter that saturates over about eight weeks,
  raising capacity and lowering error probability. `INT-03` starts four weeks late, so the
  curves are offset.
- **Entity character.** Each entity gets a document-quality profile and an approval-speed
  adder. The DACH entity is slow because it has an extra compliance step; Iberia sends more
  scanned and handwritten paperwork. These are invented traits, deliberately, so that the
  analysis has something real to find.
- **Approval as an additive model.** Base lag by transport mode, plus entity adder, plus a
  per-line-item increment, plus penalties for poor document quality, high value, and rework,
  plus lognormal noise. The OLS section of the notebook then recovers this structure; which is
  a demonstration of method, and is labelled as such rather than dressed up as a finding.
- **Lane economics.** About 42% of lanes have a cheaper alternative routing, 8–25% below
  current cost. Adoption of that alternative rises from 20% to 70% over the period, so
  identified and captured savings diverge and then converge.

## Verification

Before publishing, the outputs were checked against a denylist built from the source files: the
employer's entity names, its carriers' names, the individual named in the parcel file, and every
document number pattern appearing in the originals. No match in any committed file, including
the notebook outputs and the figure labels.

The two demo workbooks in `templates/` were rebuilt from scratch with openpyxl rather than
sanitized from the originals. This matters: a "sanitized" copy of a real workbook can retain
data in places that are easy to forget (defined names, cached formula values, hidden sheets,
data-validation source lists, comments, document metadata). Building new avoids all of it.

## If you are doing this with your own work

Three things worth carrying over:

1. **Rebuild, don't redact.** Anything derived from the original file inherits its risk surface.
2. **Keep the mechanics, drop the values.** The mechanics are what demonstrate that you
   understand the domain, and they are almost never confidential.
3. **Say what you did.** A page like this one is not a disclaimer; it is part of the work. An
   employer reading it learns that you thought about disclosure before you published, which is
   a more useful signal than any chart in the repository.
