# Milton Crew Dispatch

A self-contained browser replay of the fixed 25-crew allocation case for MIT 15.095, “Repair crews under storm uncertainty.” This is a mock decision workflow, not an operational dispatch tool; no crews were dispatched from these allocations.

## Open the replay

Open `index.html` in a browser. It loads React 18.3.1 and IBM Plex Sans/Mono from CDNs; the data, county geometry, and CMU Serif subset are embedded. Internet access is needed for the CDN scripts and IBM fonts.

## Compare animation

In **Compare plans**, change the Plan B model. County circles resize in place and the dot-plot markers move between the computed Plan A and Plan B values. The fleet, counties, and 0–8 crew scale remain fixed. The motion is only a transition between two scored endpoints; intermediate frames are not additional plans. The page respects `prefers-reduced-motion`.

## Data and rebuild

The 50 county rows are Hurricane Milton (`AL142024`) from `expected_allocation_counties.csv` at `zach-yaninek/mlopt-project` commit `bcd0d8093d19569747e57c67908cfeceb8353663`. The page recomputes all seven policy losses from that fixture and checks them against `expected_allocation_storms.csv`. It does not use the rolling variable-fleet or simulation results. See `milton-crew-dispatch-source.zip` for the editable template, pinned data builder, geometry helper, data payload, fonts, and rebuild instructions.

The ZIP’s build instructions use the team repository at the pinned commit. `build_demo_data.py` asserts that commit and the loss agreement before `assemble.py` writes the self-contained page.
