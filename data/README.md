# Data folder

TODO:
- Put your raw inputs here. Start with `samples/listings.json` (array of listings).
- Each listing should include fields like: id, title, description, location (city), price, bedrooms.
- The `ingest.py` module will normalize these into LangChain Documents.
- You can add additional sources (Markdown, CSV); update `ingest.py` loader accordingly.
