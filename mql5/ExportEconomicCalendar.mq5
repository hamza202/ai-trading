//+------------------------------------------------------------------+
//|  ExportEconomicCalendar.mq5  (robust v2)                         |
//|  Dumps the MT5 broker Economic Calendar to a CSV the backend     |
//|  ingests (scripts/ingest_macro.py) to activate the causal        |
//|  macro_* event-timing features.                                  |
//|                                                                  |
//|  v2 fixes: never filter by country in the API call (some brokers |
//|  return 0 for "US"); pull ALL events then filter by CURRENCY in   |
//|  code; ALWAYS create the file; pop an Alert() with the count so   |
//|  you can see what happened without opening the Experts tab.       |
//|                                                                  |
//|  RUN: F4 (MetaEditor) -> paste -> F7 (compile) -> in MT5 drag the |
//|  script onto a chart -> OK. Output: <Data Folder>/MQL5/Files/     |
//|  calendar_export.csv  (File -> Open Data Folder -> MQL5 -> Files). |
//|                                                                  |
//|  TZ: broker is UTC+3, so InpServerGMTOffset=3 -> UTC. Verify NFP  |
//|  lands at 13:30 UTC (12:30 in US summer); adjust if not.          |
//+------------------------------------------------------------------+
#property copyright "ai-trading"
#property version   "2.00"
#property script_show_inputs
#property strict

input datetime InpFrom            = D'2004.01.01 00:00';
input datetime InpTo              = D'2026.12.31 00:00';
input int      InpServerGMTOffset = 3;       // broker server GMT offset (UTC+3) -> subtract for UTC
input bool     InpUSDOnly         = true;    // keep only USD-currency events (gold's main drivers)
input bool     InpHighImpactOnly  = true;    // keep only high-impact events
input string   InpFileName        = "calendar_export.csv";

string ImportanceStr(const ENUM_CALENDAR_EVENT_IMPORTANCE imp)
{
   switch(imp)
   {
      case CALENDAR_IMPORTANCE_HIGH:     return "high";
      case CALENDAR_IMPORTANCE_MODERATE: return "medium";
      case CALENDAR_IMPORTANCE_LOW:      return "low";
      default:                            return "none";
   }
}

void OnStart()
{
   // Pull the WHOLE calendar in range (no country filter — that is the usual cause of 0 rows).
   MqlCalendarValue values[];
   ResetLastError();
   int total = CalendarValueHistory(values, InpFrom, InpTo, NULL, NULL);
   int err = GetLastError();

   // Always create the file so you can see output even on 0 rows.
   int fh = FileOpen(InpFileName, FILE_WRITE | FILE_CSV | FILE_ANSI, ",");
   if(fh == INVALID_HANDLE)
   {
      Alert("FileOpen FAILED err=", GetLastError(), " — cannot write the CSV.");
      return;
   }
   FileWrite(fh, "time_utc", "impact", "event", "country", "currency");

   if(total <= 0)
   {
      FileClose(fh);
      Alert("Calendar EMPTY: CalendarValueHistory returned ", total, " (err=", err,
            "). Your broker may not provide the MetaQuotes calendar, or it is not enabled. ",
            "Try: open the Calendar tab in the Toolbox and let it load, then re-run.");
      return;
   }

   long off = (long)InpServerGMTOffset * 3600;
   int written = 0;
   for(int i = 0; i < total; i++)
   {
      MqlCalendarEvent ev;
      if(!CalendarEventById(values[i].event_id, ev))
         continue;

      string impact = ImportanceStr(ev.importance);
      if(InpHighImpactOnly && impact != "high")
         continue;

      MqlCalendarCountry cc;
      string ccode = "", ccur = "";
      if(CalendarCountryById(ev.country_id, cc)) { ccode = cc.code; ccur = cc.currency; }
      if(InpUSDOnly && ccur != "USD")
         continue;

      datetime utc = (datetime)((long)values[i].time - off);
      MqlDateTime dt; TimeToStruct(utc, dt);
      string iso = StringFormat("%04d-%02d-%02dT%02d:%02d:00Z", dt.year, dt.mon, dt.day, dt.hour, dt.min);

      FileWrite(fh, iso, impact, "\"" + ev.name + "\"", ccode, ccur);
      written++;
   }
   FileClose(fh);
   Alert("DONE: ", total, " events in range, wrote ", written,
         " rows -> MQL5/Files/", InpFileName, ". Verify NFP = 13:30 UTC.");
   Print("ExportEconomicCalendar: total=", total, " written=", written, " file=", InpFileName);
}
//+------------------------------------------------------------------+
