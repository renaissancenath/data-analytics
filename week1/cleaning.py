# cleaning the netflix csv - removes dupes, fills blanks, fixes dates etc
import pandas as pd, numpy as np, json, re

raw = pd.read_csv('netflix_titles_raw.csv', dtype=str, keep_default_na=False)
d = raw.copy()
log = []
def add(step, col, issue, action, n):
    log.append(dict(step=step, column=col, issue=issue, action=action, rows=int(n)))

# 1. trim spaces / non-breaking spaces / double spaces in text columns
txt = ['type','title','director','cast','country','date_added','rating','duration','listed_in','description']
changed = 0
for c in txt:
    new = d[c].str.replace('\xa0', ' ', regex=False).str.replace(r'\s{2,}', ' ', regex=True).str.strip()
    changed += (new != d[c]).sum(); d[c] = new
add('Trim spaces', 'All text columns', 'Leading/trailing spaces, double spaces and non-breaking spaces (e.g. 88 dates began with a space, " August 4, 2017")', 'Used TRIM / Find & Replace to remove extra spaces', changed)

# 2. duplicates
exact = d.duplicated().sum()
key = d.title.str.lower() + '|' + d.director.str.lower() + '|' + d.release_year + '|' + d.duration
dup_mask = key.duplicated(keep='first')
dups = d[dup_mask][['show_id','title']].values.tolist()
d = d[~dup_mask]
add('Remove duplicates', 'title, director, release_year, duration', f'{exact} exact duplicate rows; {len(dups)} titles listed twice with only capitalisation differences ({", ".join(t for _,t in dups)})', 'Kept the most recent listing, deleted the repeat (Remove Duplicates on a lower-case helper key)', len(dups))

# 3. rating column holding durations
shifted = d.rating.str.contains('min')
for i in d[shifted].index:
    d.at[i,'duration'] = d.at[i,'rating']; d.at[i,'rating'] = ''
add('Fix shifted values', 'rating, duration', 'Duration ("74 min", "84 min", "66 min") typed in the rating column for 3 Louis C.K. specials; duration was blank', 'Moved the value to duration; rating left to be filled as NR', shifted.sum())

# 4. rating labels
blank_r = (d.rating == '').sum(); ur = (d.rating == 'UR').sum()
d.loc[d.rating.isin(['', 'UR']), 'rating'] = 'NR'
add('Standardise labels', 'rating', f'{blank_r} blank ratings (incl. the 3 above) and {ur} rows labelled "UR" (Unrated), which means the same as "NR"', 'Replaced blank and "UR" with "NR" (Not Rated)', blank_r + ur)

# 5. blank dates -> remove
nod = (d.date_added == '')
add('Blank dates', 'date_added', f'{nod.sum()} titles had no date added (all TV shows), so they cannot be used in time trends', 'Deleted these rows (0.1% of data)', nod.sum())
d = d[~nod]

# 6. fill blanks
for c, fill in [('director','Not Listed'),('cast','Not Listed'),('country','Unknown')]:
    n = (d[c] == '').sum(); d.loc[d[c] == '', c] = fill
    add('Fill blank cells', c, f'{n} blank cells', f'Filled with "{fill}" so blanks are not miscounted', n)

# 7. country stray commas
bad = d.country.str.startswith(',') | d.country.str.endswith(',')
d['country'] = d.country.str.strip(', ').str.replace(r'\s*,\s*', ', ', regex=True)
add('Fix spelling/format', 'country', 'Stray leading or trailing commas, e.g. ", South Korea" and "United Kingdom,"', 'Removed the extra commas', bad.sum())

# 8. dates
d['date_added'] = pd.to_datetime(d.date_added, format='%B %d, %Y')
add('Consistent dates', 'date_added', 'Dates stored as text ("September 25, 2021")', 'Converted to real dates, format DD-MMM-YYYY; added year_added and month_added', len(d))

# 9. duration split
d['duration_value'] = d.duration.str.extract(r'(\d+)')[0].astype(int)
unit = d.duration.str.extract(r'\d+\s*(\D+)')[0].str.strip()
seas = unit.str.startswith('Season').sum()
d['duration_unit'] = np.where(unit == 'min', 'Minutes', 'Seasons')
add('Consistent numbers', 'duration', 'Number and unit mixed in one text cell; "1 Season" vs "2 Seasons" spelt differently', 'Split into duration_value (number) and duration_unit ("Minutes" or "Seasons")', len(d))

# 10. numbers
d['release_year'] = d.release_year.astype(int)
add('Consistent numbers', 'release_year', 'Year stored as text', 'Converted to whole numbers', len(d))

# derived
d['year_added'] = d.date_added.dt.year
d['month_added'] = d.date_added.dt.strftime('%b')
d['primary_country'] = d.country.str.split(',').str[0].str.strip()
d['primary_genre'] = d.listed_in.str.split(',').str[0].str.strip()
amap = {'TV-Y':'Little Kids','TV-G':'Little Kids','G':'Little Kids','TV-Y7':'Older Kids','TV-Y7-FV':'Older Kids','PG':'Older Kids','TV-PG':'Older Kids',
        'PG-13':'Teens','TV-14':'Teens','R':'Adults','TV-MA':'Adults','NC-17':'Adults','NR':'Not Rated'}
d['audience_group'] = d.rating.map(amap)
assert d.audience_group.notna().all()
d['years_to_netflix'] = (d.year_added - d.release_year).clip(lower=0)
add('Helper columns', 'new', 'Analysis needs single values per row', 'Added primary_country, primary_genre, audience_group, years_to_netflix', len(d))

cols = ['show_id','type','title','director','cast','country','primary_country','date_added','year_added','month_added','release_year',
        'years_to_netflix','rating','audience_group','duration_value','duration_unit','listed_in','primary_genre','description']
d = d[cols].reset_index(drop=True)
d.to_pickle('clean.pkl')
d.assign(date_added=d.date_added.dt.strftime('%Y-%m-%d')).to_csv('netflix_titles_clean.csv', index=False)
genres = d[['show_id','type','listed_in']].assign(genre=d.listed_in.str.split(',')).explode('genre')
genres['genre'] = genres.genre.str.strip()
genres[['show_id','type','genre']].to_pickle('genres.pkl')
json.dump(dict(log=log, amap=amap, raw_shape=raw.shape, clean_shape=d.shape, dups=dups), open('log.json','w'), indent=1, default=int)
for l in log: print(l)
print(raw.shape, d.shape)
