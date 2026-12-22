# Data

The raw data are not redistributed here. Download them from the U.S. Geological Survey:

Smith DB, Cannon WF, Woodruff LG, Solano F, Kilburn JE, Fey DL. Geochemical and mineralogical
data for soils of the conterminous United States. U.S. Geological Survey Data Series 801; 2013.
https://doi.org/10.3133/ds801

From the "Chemistry and mineralogy data" download, place these three files in
`data/Chemistry and mineralogy data/`:

- Appendix_2a_Top5_18Sept2013.xls
- Appendix_3a_Ahorizon_18Sept2013.xls
- Appendix_4a_Chorizon_18Sept2013.xls

`code/prep.py` then writes the cleaned, merged table to `data/merged.csv`.
