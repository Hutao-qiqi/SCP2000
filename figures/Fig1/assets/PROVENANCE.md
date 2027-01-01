# Figure 1A schematic

The author's original artwork is the source for this 600 dpi rendering.
The compositor uses this PNG on machines without the editable PDF and Poppler.
It draws the current cohort label separately in `figures/Fig1/Fig1.py`.
The other panels are generated from the source data.

- Source: `SCP2000_Fig1a_editable.pdf`, SHA-256 `89935b8fb094249280744ea38487e5103b19a79182891f71de1c1d01e5ed49fd`
- Rendering: `SCP2000_Fig1a.png`, SHA-256 `56cf3962d8f1c34f082a8f31b1e197788d73129a46838d727228d57bcda405d6`
- Base code revision: `0012f8d`

```sh
pdftocairo -png -r 600 -singlefile SCP2000_Fig1a_editable.pdf figures/Fig1/assets/SCP2000_Fig1a
python figures/compose.py Fig1 --source-data "$SCP2000_SOURCE_DATA_ROOT"
```
