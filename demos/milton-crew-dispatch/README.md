# Milton Crew Dispatch

A self-contained browser replay of the fixed 25-crew allocation case for MIT 15.095, “Repair crews under storm uncertainty.” This is a mock decision workflow, not an operational dispatch tool; no crews were dispatched from these allocations. The advisory is archival; the model feature design was selected retrospectively using storms including Milton, so the comparison is not an independent holdout.

## Open the replay

Open `index.html` in a browser. React loads from cdnjs. Geist, Inter, the data and the Ship Notes Graph View component are bundled in the page. Under Compare plans, choose Network for county-level allocation changes. Reduced-motion mode provides the county list. Component: https://github.com/aqualang89/shipnotes-components/tree/main/components/graph-view (MIT).

## Compare animation

In **Compare plans**, change the Plan B model. County circles resize in place and the dot-plot markers move between the computed Plan A and Plan B values. The fleet, counties, and 0–8 crew scale remain fixed. The motion is only a transition between two scored endpoints; intermediate frames are not additional plans. The page respects `prefers-reduced-motion`.

## Data and rebuild

The 50 county rows are Hurricane Milton (`AL142024`) from `expected_allocation_counties.csv` at `zach-yaninek/mlopt-project` commit `bcd0d8093d19569747e57c67908cfeceb8353663`. The page recomputes all seven policy losses from that fixture and checks them against `expected_allocation_storms.csv`. It does not use the rolling variable-fleet or simulation results. See `milton-crew-dispatch-source.zip` for the editable template, pinned data builder, geometry helper, data payload, fonts, and rebuild instructions.

The ZIP’s build instructions use the exact committed blobs at the pinned ref even if the working copy is dirty or on a different branch. `build_demo_data.py` asserts all seven losses before `assemble.py` writes the portable page.

Light and Dark in the header remember the selected palette when browser storage is available. The theme and view selectors use Ship Notes CONTACT (MIT). The advisory forecast and observed track each draw once when opened. Reduced motion shows their endpoints immediately.
