# F1 Strategy Optimizer — Canonical Data Dictionary

| Column | Dtype | Unit | Source | Availability | Description |
|---|---|---|---|---|---|
| `season` | `int64` | year | OpenF1 sessions | `static` | Championship season year |
| `session_key` | `int64` | id | OpenF1 sessions | `static` | Unique OpenF1 session identifier |
| `meeting_key` | `int64` | id | OpenF1 sessions | `static` | Unique OpenF1 Grand Prix meeting identifier |
| `circuit_short_name` | `string` | text | OpenF1 sessions | `static` | Circuit short name (e.g. Lusail) |
| `country_name` | `string` | text | OpenF1 sessions | `static` | Host country name |
| `session_name` | `string` | text | OpenF1 sessions | `static` | Session label (Practice 1, Qualifying, Race) |
| `driver_number` | `int64` | car_no | OpenF1 laps/drivers | `static` | Car racing number |
| `driver_code` | `string` | code | OpenF1 drivers | `static` | Three-letter driver acronym (e.g. VER, NOR) |
| `team_name` | `string` | text | OpenF1 drivers | `static` | Constructor / team name |
| `lap_number` | `int64` | lap | OpenF1 laps | `in_race` | 1-indexed race/session lap number |
| `date_start` | `datetime64[ns, UTC]` | UTC timestamp | OpenF1 laps | `in_race` | UTC timestamp when lap started |
| `lap_duration` | `float64` | seconds | OpenF1 laps | `in_race` | Total lap time in seconds |
| `duration_sector_1` | `float64` | seconds | OpenF1 laps | `in_race` | Sector 1 time in seconds |
| `duration_sector_2` | `float64` | seconds | OpenF1 laps | `in_race` | Sector 2 time in seconds |
| `duration_sector_3` | `float64` | seconds | OpenF1 laps | `in_race` | Sector 3 time in seconds |
| `is_pit_out_lap` | `bool` | flag | OpenF1 laps | `in_race` | True if driver exited pit lane at start of this lap |
| `i1_speed` | `float64` | km/h | OpenF1 laps | `in_race` | Intermediate 1 speed trap |
| `i2_speed` | `float64` | km/h | OpenF1 laps | `in_race` | Intermediate 2 speed trap |
| `st_speed` | `float64` | km/h | OpenF1 laps | `in_race` | Main straight speed trap |
| `stint_number` | `float64` | count | OpenF1 stints | `in_race` | 1-indexed stint number for driver in session |
| `compound` | `string` | category | OpenF1 stints | `in_race` | Tyre compound (SOFT, MEDIUM, HARD, INTERMEDIATE, WET) |
| `tyre_age_at_start` | `float64` | laps | OpenF1 stints | `in_race` | Prior laps on this tyre set before stint started |
| `tyre_age` | `float64` | laps | Derived (tyre_age_at_start + lap_in_stint) | `in_race` | Cumulative laps on tyre set at this lap |
| `air_temperature` | `float64` | degC | OpenF1 weather | `in_race` | Nearest prior air temperature |
| `track_temperature` | `float64` | degC | OpenF1 weather | `in_race` | Nearest prior track surface temperature |
| `humidity` | `float64` | % | OpenF1 weather | `in_race` | Nearest prior relative humidity |
| `rainfall` | `float64` | 0/1 | OpenF1 weather | `in_race` | Rainfall indicator (0 dry, 1 rain) |
| `wind_speed` | `float64` | m/s | OpenF1 weather | `in_race` | Wind speed |
| `track_status` | `string` | category | OpenF1 race_control | `in_race` | Active track condition (GREEN, YELLOW, VSC, SC, RED) |
| `is_pit_in_lap` | `bool` | flag | OpenF1 pit | `in_race` | True if a pit stop occurred on this lap |
| `pit_duration` | `float64` | seconds | OpenF1 pit | `in_race` | Total pit-lane time from entry to exit |
| `stop_duration` | `float64` | seconds | OpenF1 pit | `in_race` | Stationary pit-box tyre change duration |
| `position_at_lap_start` | `float64` | rank | OpenF1 position | `in_race` | Driver running position just before lap |
