from scapy.all import rdpcap
import pandas as pd
import sys
from sklearn.cluster import DBSCAN
import numpy as np
import os

# ========== PACKET PARSING ==========

def parse_packet(payload):
    if len(payload) < 10 or payload[0:4] != b'\x01\x02\xaa\xbb':
        return []

    try:
        acp = int.from_bytes(payload[6:8], 'big')
        number_of_targets = payload[9]
        if number_of_targets < 1:
            return []

        results = []
        base_offset = 10
        target_block_size = 50

        for i in range(number_of_targets):
            start = base_offset + i * target_block_size
            if len(payload) < start + 13:
                break

            range_val_raw = int.from_bytes(payload[start     : start+4], 'big')
            range_val = range_val_raw / 100

            code_val  = oct(int.from_bytes(payload[start+4 : start+6], 'big'))[2:]
            sigma     = int.from_bytes(payload[start+8  : start+10], 'big')
            delta     = int.from_bytes(payload[start+10 : start+12], 'big', signed=False)
            sign_byte = payload[start+12]
            sign      = 0 if sign_byte == 0 else 1

            azimuth = round((360 / 4096) * acp, 2)
            sigma_delta = sigma - delta

            results.append({
                "code": code_val,
                "range": range_val,
                "sigma": sigma,
                "delta": delta,
                "sigma_delta": sigma_delta,
                "acp": acp,
                "azimuth": azimuth,
                "sign": sign
            })

        return results

    except Exception as e:
        print("Parse error:", e)
        return []

# ========== PCAP TO DATA ROWS ==========

def process_pcap(file_path):
    packets = rdpcap(file_path)
    rows = []
    prev_acp = None
    scan_no = 1
    total = len(packets)

    def print_progress(idx, total, bar_len=40):
        percent = float(idx) / total
        arrow = '-' * int(round(percent * bar_len) - 1) + '>' if percent > 0 else ''
        spaces = ' ' * (bar_len - len(arrow))
        sys.stdout.write(f'\rProcessing packets: [{arrow}{spaces}] {int(percent*100)}%')
        sys.stdout.flush()

    for idx, pkt in enumerate(packets):
        if pkt.haslayer("Raw"):
            payload = bytes(pkt["Raw"].load)
            hits = parse_packet(payload)
            for data in hits:
                if prev_acp is not None and data["acp"] < prev_acp:
                    scan_no += 1
                prev_acp = data["acp"]
                data["scan_no"] = scan_no
                data["index"] = len(rows)  # maintain order
                rows.append(data)
        if idx % max(1, total // 100) == 0 or idx == total - 1:
            print_progress(idx + 1, total)

    print()  # Newline after progress bar
    return rows

# ========== DBSCAN CLUSTER FILTERING ==========

def filter_with_dbscan(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    valid_indices = set()

    for code, group in df.groupby('code'):
        if len(group) < 5:
            continue  # skip small groups

        X = group[['azimuth', 'range']].values
        db = DBSCAN(eps=5.0, min_samples=8).fit(X)  # Tune eps/min_samples as needed
        group['cluster'] = db.labels_

        for cluster_id in set(db.labels_):
            if cluster_id == -1:
                continue  # noise
            cluster_indices = group[group['cluster'] == cluster_id]['index'].tolist()
            valid_indices.update(cluster_indices)

    # Filter valid rows and sort to preserve plotting order
    filtered_df = df[df['index'].isin(valid_indices)].sort_values('index').drop(columns=['index'])
    return filtered_df

# ========== SHIFT AZIMUTH CALCULATION ==========

def apply_shift(df):
    if df.empty:
        return df

    result = []
    for (code, scan_no), group in df.groupby(['code', 'scan_no']):
        group = group.copy()
        # Determine central azimuth as azimuth where sigma_delta is max in this group
        central_azimuth = group.loc[group['sigma_delta'].idxmax(), 'azimuth']
        def compute_shift(x):
            return 5.65 - 8.88e-7 * x - 4.32e-5 * x**2 + 4.52e-8 * x**3
        group['azimuth_diff'] = group['azimuth'] - central_azimuth
        group['shift_delta'] = group['azimuth_diff'].apply(compute_shift)
        group['shift_azimuth'] = group['azimuth'] + group['shift_delta']
        result.append(group)
    return pd.concat(result, ignore_index=True)

# ========== EXCEL OUTPUT ==========

def write_to_csv(rows, output_path):
    if not rows:
        print("No data extracted.")
        return

    filtered_df = filter_with_dbscan(rows)

    if filtered_df.empty:
        print("No valid data after DBSCAN filtering.")
        return

    # Apply azimuth shift computation
    shifted_df = apply_shift(filtered_df)

    # Sort by original index to preserve pcap order
    if 'index' in shifted_df.columns:
        shifted_df = shifted_df.sort_values('index')

    columns_to_save = [
        "scan_no", "code", "range", "sigma", "delta", "sigma_delta",
        "acp", "azimuth", "azimuth_diff", "shift_azimuth", "sign"
    ]

    shifted_df[columns_to_save].to_csv(output_path, index=False)
    print(f"✅ Cleaned CSV saved to: {output_path}")

# ========== MAIN ==========

if __name__ == "__main__":
    if len(sys.argv) >= 3:
        pcap_path = sys.argv[1]
        csv_path = sys.argv[2]
    else:
        print("Usage: python transform.py <input.pcap> <output.csv>")
        sys.exit(1)

    if not os.path.isfile(pcap_path):
        print(f"Error: File not found: {pcap_path}")
        sys.exit(2)
    if not pcap_path.lower().endswith('.pcap'):
        print("Error: Input file must be a .pcap file.")
        sys.exit(3)
    if not csv_path.lower().endswith('.csv'):
        print("Error: Output file must be a .csv file.")
        sys.exit(3)

    try:
        all_rows = process_pcap(pcap_path)
        write_to_csv(all_rows, csv_path)
    except Exception as e:
        print(f"Error during processing: {e}")
        sys.exit(4)
