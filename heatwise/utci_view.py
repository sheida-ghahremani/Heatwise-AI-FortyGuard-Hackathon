"""Route-segment UTCI maps with a shared continuous color scale."""
import folium
from branca.colormap import LinearColormap
from .routing import _edge_for_weight


def build_utci_route_map(graph, route, minimum, maximum, metric="UTCI"):
    coordinates = [(graph.nodes[n]["y"], graph.nodes[n]["x"]) for n in route.nodes]
    fmap = folium.Map(location=coordinates[0], tiles="OpenStreetMap", control_scale=True)
    scale = LinearColormap(
        ["#195ab6", "#278f9a", "#e3a316", "#c84024", "#8a183b"],
        vmin=minimum, vmax=maximum,
        caption=f"{metric} (°C)",
    )
    scale.width = 220
    scale.height = 50
    for u, v in zip(route.nodes, route.nodes[1:]):
        edge = _edge_for_weight(graph, u, v, route.routing_weight)
        geometry = edge.get("geometry")
        points = ([(y, x) for x, y in geometry.coords] if geometry is not None
                  else [(graph.nodes[u]["y"], graph.nodes[u]["x"]),
                        (graph.nodes[v]["y"], graph.nodes[v]["x"])])
        value = float(edge[metric.lower()+"_c"])
        folium.PolyLine(points, color="white", weight=8, opacity=1).add_to(fmap)
        folium.PolyLine(points, color=scale(value), weight=5, opacity=1,
                        tooltip=f"{metric} {value:.1f} °C").add_to(fmap)
    for label, point in [("A", coordinates[0]), ("B", coordinates[-1])]:
        folium.Marker(point, tooltip=label, icon=folium.DivIcon(
            html=f'<b style="background:white;border:1px solid black;padding:4px">{label}</b>'
        )).add_to(fmap)
    scale.add_to(fmap)
    return fmap


def render_utci_tab(graph, routes_by_metric):
    import math
    import pandas as pd
    import streamlit as st
    from streamlit_folium import st_folium
    st.subheader("Independent UTCI and PET route analyses")
    st.caption("UTCI describes standardized environmental thermal stress. PET uses the selected age, activity and clothing. Each analysis selects its own routes; loads and color scales are index-specific.")
    for metric in ("UTCI", "PET"):
        routes = routes_by_metric[metric]
        threshold = 26 if metric == "UTCI" else 29
        field = metric.lower()+"_c"
        st.markdown(f"### {metric}-optimized routes")
        values = [float(_edge_for_weight(graph,u,v,r.routing_weight)[field]) for r in routes for u,v in zip(r.nodes,r.nodes[1:])]
        minimum, maximum = math.floor(min(values)), math.ceil(max(values))
        maximum = max(maximum, minimum+1)
        points = [(graph.nodes[n]["y"],graph.nodes[n]["x"]) for r in routes for n in r.nodes]
        bounds = [[min(p[0] for p in points),min(p[1] for p in points)],[max(p[0] for p in points),max(p[1] for p in points)]]
        curves = []; exports = []
        for column, route in zip(st.columns(3), routes):
            time = burden = 0.0
            curves.append({"Elapsed time (min)":0.0, "Route":route.name, "Cumulative load":0.0})
            for u,v in zip(route.nodes,route.nodes[1:]):
                edge = _edge_for_weight(graph,u,v,route.routing_weight)
                dt = float(edge["duration_min"])
                burden += max(0,float(edge[field])-threshold)*dt
                time += dt
                curves.append({"Elapsed time (min)":time,"Route":route.name,"Cumulative load":burden})
                exports.append({"optimization_index":metric,"route":route.name,"elapsed_min":time,"utci_c":edge["utci_c"],"pet_c":edge["pet_c"],"cumulative_index_excess_c_min":burden,"threshold_c":threshold})
            with column:
                st.markdown(f"**{route.name}**")
                st.caption(f"{route.duration_min:.1f} min · {route.distance_m/1000:.2f} km · {metric} load {burden:.1f} °C·min above {threshold} °C")
                st.caption(f"Mean UTCI {route.average_utci_c:.1f} °C · Mean PET {route.average_pet_c:.1f} °C")
                fmap = build_utci_route_map(graph,route,minimum,maximum,metric)
                fmap.fit_bounds(bounds,padding=(20,20))
                st_folium(fmap,height=480,use_container_width=True,returned_objects=[],key=metric+"_"+route.name)
        st.line_chart(pd.DataFrame(curves),x="Elapsed time (min)",y="Cumulative load",color="Route",x_label="Elapsed walking time (min)",y_label=f"Cumulative {metric} excess above {threshold} °C (°C·min)")
        st.download_button(f"Download {metric} route segments (CSV)",pd.DataFrame(exports).to_csv(index=False).encode(),file_name=f"heatwise_{metric.lower()}_segments.csv",mime="text/csv",on_click="ignore")
