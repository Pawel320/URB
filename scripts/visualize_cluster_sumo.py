import argparse
import ast
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

NET_DIR = os.path.join(ROOT_DIR, "networks", "ingolstadt_custom2")
DEFAULT_NET_FILE = os.path.join(NET_DIR, "ingolstadt_custom2.net.xml")
DEFAULT_AGENTS_FILE = os.path.join(NET_DIR, "agents.csv")
DEFAULT_OD_FILE = os.path.join(NET_DIR, "od_ingolstadt_custom2.txt")
DEFAULT_GROUPING_FILE = os.path.join(
    ROOT_DIR, "config", "groupings", "full_start", "ingolstadt_custom2_full_a1.0_b0.2_k50.csv"
)


def load_cluster_T_ids(grouping_csv: str) -> set[int]:
    """Wczytuje identyfikatory pojazdów należących do klastra T (cluster == 1)."""
    df = pd.read_csv(grouping_csv)
    return set(df.loc[df["cluster"] == 1, "agent_id"].astype(int).tolist())


def load_od_mapping(od_file: str) -> tuple[list[str], list[str]]:
    """Wczytuje listy krawędzi origins i destinations z pliku od_*.txt."""
    with open(od_file, "r", encoding="utf-8") as f:
        od_dict = ast.literal_eval(f.read())
    return od_dict["origins"], od_dict["destinations"]


def build_colored_trips_file(
    agents_csv: str,
    od_file: str,
    t_ids: set[int],
    out_rou_file: str,
) -> tuple[int, int]:
    """Buduje plik .rou.xml z tagami <trip> bezpośrednio z agents.csv i od_*.txt."""
    origins, destinations = load_od_mapping(od_file)
    agents_df = pd.read_csv(agents_csv).sort_values(by=["start_time", "id"]).reset_index(drop=True)

    routes_root = ET.Element("routes")
    red_count = 0
    gray_count = 0

    for row in agents_df.itertuples(index=False):
        agent_id = int(row.id)
        depart = str(row.start_time)
        from_edge = origins[int(row.origin)]
        to_edge = destinations[int(row.destination)]

        if agent_id in t_ids:
            color = "255,0,0"      # Czerwony = klaster T
            red_count += 1
        else:
            color = "180,180,180"  # Szary = tło (spoza T)
            gray_count += 1

        ET.SubElement(
            routes_root,
            "trip",
            id=str(agent_id),
            depart=depart,
            **{"from": from_edge, "to": to_edge, "color": color},
        )

    tree = ET.ElementTree(routes_root)
    ET.indent(tree, space="  ")
    tree.write(out_rou_file, encoding="utf-8", xml_declaration=True)

    print(f"Wygenerowano trasy -> Klaster T (czerwone): {red_count} | Tło (szare): {gray_count}")
    return red_count, gray_count


def create_gui_settings(out_settings_file: str):
    """Powiększa pojazdy w sumo-gui i ustawia płynne tempo podglądu."""
    settings_xml = """<viewsettings>
    <scheme name="standard"/>
    <vehicles vehicleQuality="2" minSize="5.0" vehicleExaggeration="3.5" showBlinker="0"/>
    <delay value="200"/>
</viewsettings>
"""
    with open(out_settings_file, "w", encoding="utf-8") as f:
        f.write(settings_xml)


def main():
    parser = argparse.ArgumentParser(description="Wizualizacja klastra T w sumo-gui na bazie agents.csv.")
    parser.add_argument("--grouping-file", default=DEFAULT_GROUPING_FILE, help="Plik CSV z podziałem na klaster T")
    parser.add_argument("--net-file", default=DEFAULT_NET_FILE, help="Plik .net.xml sieci")
    parser.add_argument("--agents-file", default=DEFAULT_AGENTS_FILE, help="Plik agents.csv")
    parser.add_argument("--od-file", default=DEFAULT_OD_FILE, help="Plik od_*.txt z krawędziami")
    parser.add_argument("--sumo-binary", default="sumo-gui", help="Ścieżka do sumo-gui")
    args = parser.parse_args()

    t_ids = load_cluster_T_ids(args.grouping_file)
    print(f"Wczytano {len(t_ids)} agentów z klastra T z pliku: {args.grouping_file}")

    tmp_dir = tempfile.mkdtemp(prefix="sumo_vis_T_")
    colored_trips = os.path.join(tmp_dir, "colored_trips.rou.xml")
    gui_settings = os.path.join(tmp_dir, "gui_settings.xml")

    build_colored_trips_file(args.agents_file, args.od_file, t_ids, colored_trips)
    create_gui_settings(gui_settings)

    cmd = [
        args.sumo_binary,
        "-n", args.net_file,
        "-r", colored_trips,
        "-g", gui_settings,
        "--ignore-route-errors",
    ]
    print(f"Uruchamiam: {' '.join(cmd)}")
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()