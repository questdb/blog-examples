(* Tank T-101 level control.
   P-101 fills the tank; a consumer draws water out on a varying demand.
   The plant I/O is polled from the remote IO (the plant simulator) by the
   runtime's Modbus master plugin. The HMI reads and writes this PLC through
   the Modbus slave plugin. *)

PROGRAM tank_control
  VAR
    (* Remote IO inputs, discrete (Modbus FC2 from the plant) *)
    pump_running   AT %IX0.0 : BOOL;   (* P-101 run feedback *)
    pump_tripped   AT %IX0.1 : BOOL;   (* motor overload relay tripped *)
    level_hh       AT %IX0.2 : BOOL;   (* LSHH-101 high-high level switch *)

    (* Remote IO inputs, analog (Modbus FC4 from the plant) *)
    level_raw      AT %IW0 : INT;      (* LT-101, 0.1 % *)
    inflow_raw     AT %IW1 : INT;      (* FT-101, 0.1 m3/h *)
    outflow_raw    AT %IW2 : INT;      (* FT-102, 0.1 m3/h *)
    current_raw    AT %IW3 : INT;      (* P-101 motor current, 0.1 A *)

    (* Remote IO outputs (Modbus FC15 to the plant) *)
    pump_cmd       AT %QX0.0 : BOOL;   (* P-101 run command *)
    trip_reset_out AT %QX0.1 : BOOL;   (* overload relay reset pulse *)

    (* HMI commands: coils the HMI writes *)
    hmi_reset      AT %QX1.0 : BOOL;   (* acknowledge and reset alarms *)
    hmi_manual     AT %QX1.1 : BOOL;   (* FALSE = auto, TRUE = manual *)
    hmi_manual_run AT %QX1.2 : BOOL;   (* run P-101 in manual *)

    (* Status for the HMI: holding registers the HMI reads *)
    state          AT %QW0 : INT;      (* 0 idle, 1 filling, 2 manual, 3 fault *)
    alarms         AT %QW1 : INT;      (* bit 0 trip, 1 high-high, 2 low, 3 fail to start *)
    pump_starts    AT %QW2 : INT;      (* rising edges of the run feedback *)

    (* Setpoints, shown on and written by the HMI *)
    sp_start       AT %QW3 : INT;      (* start filling at or below, 0.1 % *)
    sp_stop        AT %QW4 : INT;      (* stop filling at or above, 0.1 % *)
  END_VAR
  VAR
    want_run       : BOOL := FALSE;
    trip_latched   : BOOL := FALSE;
    hh_latched     : BOOL := FALSE;
    fts_latched    : BOOL := FALSE;
    low_level      : BOOL := FALSE;
    reset_edge     : R_TRIG;
    run_edge       : R_TRIG;
    reset_pulse    : TP;
    fail_to_start  : TON;
    alarm_word     : INT;
  END_VAR

  (* Setpoints: defaults after a cold start, and refuse values that make no sense *)
  IF sp_start <= 0 OR sp_start >= 1000 THEN sp_start := 400; END_IF;
  IF sp_stop <= sp_start OR sp_stop > 950 THEN sp_stop := 800; END_IF;

  (* Latch the alarms. They clear only on reset, and only once the cause is gone.
     The overload relay needs the reset pulse before its contact drops, so the
     trip does not re-latch while the pulse is out; if the relay is still
     tripped after it, the trip latches again. *)
  IF pump_tripped AND NOT reset_pulse.Q THEN trip_latched := TRUE; END_IF;
  IF level_hh THEN hh_latched := TRUE; END_IF;
  fail_to_start(IN := pump_cmd AND NOT pump_running AND NOT pump_tripped, PT := T#3s);
  IF fail_to_start.Q THEN fts_latched := TRUE; END_IF;
  low_level := level_raw < 100;

  reset_edge(CLK := hmi_reset);
  IF reset_edge.Q THEN
    IF NOT level_hh THEN hh_latched := FALSE; END_IF;
    trip_latched := FALSE;
    fts_latched := FALSE;
  END_IF;
  hmi_reset := FALSE;   (* the HMI button is a momentary command *)

  (* One second pulse to the overload relay on reset *)
  reset_pulse(IN := reset_edge.Q, PT := T#1s);
  trip_reset_out := reset_pulse.Q;

  (* Auto: fill between the start and stop levels. Manual: operator decides. *)
  IF hmi_manual THEN
    want_run := hmi_manual_run;
  ELSIF level_raw <= sp_start THEN
    want_run := TRUE;
  ELSIF level_raw >= sp_stop THEN
    want_run := FALSE;
  END_IF;

  (* Interlocks win over both modes *)
  pump_cmd := want_run AND NOT trip_latched AND NOT hh_latched
              AND NOT fts_latched AND NOT level_hh;

  (* Status for the HMI *)
  IF trip_latched OR hh_latched OR fts_latched THEN
    state := 3;
  ELSIF hmi_manual THEN
    state := 2;
  ELSIF pump_cmd THEN
    state := 1;
  ELSE
    state := 0;
  END_IF;

  alarm_word := 0;
  IF trip_latched THEN alarm_word := alarm_word + 1; END_IF;
  IF hh_latched THEN alarm_word := alarm_word + 2; END_IF;
  IF low_level THEN alarm_word := alarm_word + 4; END_IF;
  IF fts_latched THEN alarm_word := alarm_word + 8; END_IF;
  alarms := alarm_word;

  run_edge(CLK := pump_running);
  IF run_edge.Q THEN pump_starts := pump_starts + 1; END_IF;
END_PROGRAM

CONFIGURATION Config0
  RESOURCE Res0 ON PLC
    TASK main_task(INTERVAL := T#50ms, PRIORITY := 0);
    PROGRAM instance0 WITH main_task : tank_control;
  END_RESOURCE
END_CONFIGURATION
