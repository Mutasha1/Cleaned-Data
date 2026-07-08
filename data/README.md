# Zambia DHS data layout

Upload your local Windows folders into this `data/` directory, keeping the same folder names.

## Expected folders

```
data/
  ZMBR42DT_2001/
  ZMIR42DT_2001/
  ZMBR51DT_2007/
  ZMIR51DT_2007/
  ZMBR61DT_2014/
  ZMIR61DT_2014/
  ZMBR71DT_2018/
  ZMIR71DT_2018/
  ZMBR81DT_2024/
  ZMIR81DT_2024/
```

Each folder should contain the DHS `.DTA` recode file (for example `ZMBR42FL.DTA`, `ZMIR42FL.DTA`).

## How to upload from Windows

Because cloud agents cannot read `C:\...` paths directly, copy or upload the folders into `/workspace/data/`.

Example PowerShell copy if you sync the repo locally:

```powershell
Copy-Item "C:\Masters\Projects phase II\Poisson_IR\ZM*" -Destination ".\data\" -Recurse
```

## Prepare pooled analysis data

```bash
python3 scripts/prepare_zambia_u5m_data.py
```

Outputs:

- `output/zambia_u5m_mother_pooled.csv`
- `output/zambia_u5m_wave_summary.csv`
