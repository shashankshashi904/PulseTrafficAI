/*
 * PulseTrafficAI
 * Phase 2 - Emergency Journey & ETA Facilitation
 */

(() => {
    "use strict";

    const API_BASE = "http://127.0.0.1:8000";
    const API_ROOT = "/api/v1/emergency";

    const DEFAULT_NORMAL_SPEED_KMH = 30;
    const DEFAULT_CLEARANCE_SPEED_KMH = 40;

    const state = {
        requests: [],
        ambulances: [],
        sensors: [],
        selectedRequest: null,
        lastResult: null,
        charts: {},
        routeMap: null,
        routeLayer: null,
        markerLayer: null
    };

    const $ = id => document.getElementById(id);

    // ========================================================
    // MESSAGE HANDLING
    // ========================================================

    function showMessage(message, isError = false) {
        const box = $("journeyMessage");
        if (!box) return;

        box.textContent = message;
        box.className = isError
            ? "emergency-message error"
            : "emergency-message success";
        box.style.display = "block";
    }

    function setText(id, value) {
        const element = $(id);
        if (element) element.textContent = value ?? "--";
    }

    // ========================================================
    // API HELPER
    // ========================================================

    async function api(path, options = {}) {
        const response = await fetch(
            `${API_BASE}${API_ROOT}${path}`,
            {
                ...options,
                headers: {
                    "Content-Type": "application/json",
                    ...(options.headers || {})
                }
            }
        );

        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
            const detail = data.detail;

            throw new Error(
                typeof detail === "string"
                    ? detail
                    : detail
                        ? JSON.stringify(detail)
                        : `Request failed (${response.status})`
            );
        }

        return data;
    }

    // ========================================================
    // DROPDOWN HELPERS
    // ========================================================

    function addPlaceholder(select, label) {
        if (!select) return;

        select.replaceChildren();

        const option = document.createElement("option");
        option.value = "";
        option.textContent = label;

        select.appendChild(option);
    }

    function fillSensorSelect(select, selectedValue = null) {
        if (!select) return;

        addPlaceholder(select, "Select sensor location");

        state.sensors.forEach(sensor => {
            const option = document.createElement("option");

            option.value = String(sensor.node);
            option.textContent =
                `${sensor.node} - ${sensor.name || "Sensor"} ` +
                `(${sensor.station_id || sensor.node})`;

            select.appendChild(option);
        });

        if (selectedValue !== null && selectedValue !== undefined) {
            select.value = String(selectedValue);
        }
    }

    function haversineKm(lat1, lon1, lat2, lon2) {
        const toRadians = value => value * Math.PI / 180;
        const dLat = toRadians(lat2 - lat1);
        const dLon = toRadians(lon2 - lon1);
        const a = Math.sin(dLat / 2) ** 2 +
            Math.cos(toRadians(lat1)) * Math.cos(toRadians(lat2)) *
            Math.sin(dLon / 2) ** 2;
        return 6371 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
    }

    function populateHospitalSensorSelect(request, selectedValue = null) {
        const select = $("journeySensorC");
        if (!select) return;
        addPlaceholder(select, "Select nearest hospital location sensor");

        const incidentNode = request?.sensor_node;
        const incidentSensor = state.sensors.find(sensor =>
            Number(sensor.node) === Number(incidentNode)
        );

        const candidates = state.sensors
            .filter(sensor => Number(sensor.node) !== Number(incidentNode))
            .map(sensor => {
                let distance = null;
                if (incidentSensor && incidentSensor.latitude != null &&
                    incidentSensor.longitude != null && sensor.latitude != null &&
                    sensor.longitude != null) {
                    distance = haversineKm(
                        Number(incidentSensor.latitude), Number(incidentSensor.longitude),
                        Number(sensor.latitude), Number(sensor.longitude)
                    );
                }
                return { ...sensor, distance_from_b_km: distance };
            })
            .sort((a, b) => {
                if (a.distance_from_b_km == null && b.distance_from_b_km == null) return Number(a.node) - Number(b.node);
                if (a.distance_from_b_km == null) return 1;
                if (b.distance_from_b_km == null) return -1;
                return a.distance_from_b_km - b.distance_from_b_km;
            });

        candidates.forEach(sensor => {
            const option = document.createElement("option");
            option.value = String(sensor.node);
            const distanceLabel = sensor.distance_from_b_km == null
                ? "distance unavailable"
                : `${sensor.distance_from_b_km.toFixed(2)} km from B`;
            option.textContent = `${sensor.node} - ${sensor.name || "Sensor"} (${sensor.station_id || sensor.node}) · ${distanceLabel}`;
            select.appendChild(option);
        });

        const valueToRestore = selectedValue ?? request?.hospital_sensor_node;
        if (valueToRestore != null) select.value = String(valueToRestore);
    }

    function getRequestId(request) {
        return request?.id ?? request?.request_id ?? null;
    }

    function getRequestStage(request) {
        return request?.journey_stage || "ASSIGNED";
    }

    // ========================================================
    // REQUEST DROPDOWN
    // ========================================================

    function populateRequestDropdown() {
        const select = $("journeyRequest");
        if (!select) return;

        const previous = select.value;

        addPlaceholder(
            select,
            "Select an assigned emergency request"
        );

        const assigned = state.requests.filter(request =>
            request.status === "ASSIGNED" &&
            request.assigned_ambulance_id !== null &&
            request.assigned_ambulance_id !== undefined &&
            getRequestStage(request) !== "COMPLETED"
        );

        assigned.forEach(request => {
            const option = document.createElement("option");

            option.value = String(getRequestId(request));

            const ambulance = state.ambulances.find(item =>
                Number(item.id) ===
                Number(request.assigned_ambulance_id)
            );

            option.textContent =
                `Request #${getRequestId(request)} | ` +
                `${request.incident_type || "Emergency"} | ` +
                `Incident sensor B: ${request.sensor_node} | ` +
                `Ambulance: ${
                    ambulance?.vehicle_number ||
                    request.assigned_ambulance_id
                }`;

            select.appendChild(option);
        });

        if (
            previous &&
            [...select.options].some(o => o.value === previous)
        ) {
            select.value = previous;
        }
    }

    // ========================================================
    // AMBULANCE INFORMATION
    // ========================================================

    function populateAmbulanceDropdown(request) {
        const select = $("journeyAmbulance");
        if (!select) return;

        addPlaceholder(select, "Assigned ambulance");

        if (!request) return;

        const ambulance = state.ambulances.find(item =>
            Number(item.id) ===
            Number(request.assigned_ambulance_id)
        );

        if (ambulance) {
            const option = document.createElement("option");

            option.value = String(ambulance.id);
            option.textContent =
                `${ambulance.vehicle_number} - ` +
                `${ambulance.driver_name}`;

            select.appendChild(option);
            select.value = String(ambulance.id);

        } else if (request.assigned_ambulance_id) {
            const option = document.createElement("option");

            option.value =
                String(request.assigned_ambulance_id);

            option.textContent =
                `Ambulance #${request.assigned_ambulance_id}`;

            select.appendChild(option);

            select.value =
                String(request.assigned_ambulance_id);
        }
    }

    // ========================================================
    // BUTTON STATE
    // ========================================================

    function setButtonState(id, enabled) {
        const button = $(id);
        if (button) button.disabled = !enabled;
    }

    // ========================================================
    // JOURNEY CONTROLS
    // ========================================================

    function updateJourneyControls(request) {
        const stage = getRequestStage(request);

        const assigned = Boolean(
            request &&
            request.status === "ASSIGNED"
        );

        if ($("journeyStage")) {
            $("journeyStage").value = stage;
        }

        // SENSOR B

        if ($("journeySensorB")) {
            const incidentNode = request?.sensor_node;

            const incidentSensor = state.sensors.find(sensor =>
                Number(sensor.node) === Number(incidentNode)
            );

            if (
                incidentNode === null ||
                incidentNode === undefined
            ) {
                $("journeySensorB").value = "";

            } else if (incidentSensor) {
                const roadName =
                    incidentSensor.name || "Road name unavailable";

                const stationId =
                    incidentSensor.station_id || "Station ID unavailable";

                $("journeySensorB").value =
                    `${incidentNode} - ${roadName} (${stationId})`;

            } else {
                $("journeySensorB").value =
                    `${incidentNode} - Sensor metadata unavailable`;
            }
        }

        // SENSOR A

        if ($("journeySensorA")) {
            $("journeySensorA").value =
                request?.source_sensor_node != null
                    ? String(request.source_sensor_node)
                    : "";
        }

        // Sensor C candidates are ordered nearest-to-farthest from incident Sensor B.
        populateHospitalSensorSelect(request, request?.hospital_sensor_node ?? null);

        const sourceAlreadySaved =
            request?.source_sensor_node != null;

        const canSetA =
            assigned &&
            stage === "ASSIGNED" &&
            !sourceAlreadySaved;

        const canMarkReached =
            assigned &&
            stage === "ASSIGNED" &&
            sourceAlreadySaved;

        const canSetC =
            assigned &&
            stage === "REACHED_INCIDENT";

        const canGenerateAB =
            assigned &&
            stage === "ASSIGNED" &&
            sourceAlreadySaved;

        const canGenerateBC =
            assigned &&
            stage === "TRANSPORTING_TO_HOSPITAL" &&
            request?.hospital_sensor_node != null;

        const canComplete = canGenerateBC;

        setButtonState("saveSourceSensorButton", canSetA);
        setButtonState("markReachedButton", canMarkReached);
        setButtonState("generateABButton", canGenerateAB);
        setButtonState("saveHospitalButton", canSetC);
        setButtonState("generateBCButton", canGenerateBC);
        setButtonState("completeJourneyButton", canComplete);

        if ($("journeySensorA")) {
            $("journeySensorA").disabled = !canSetA;
        }

        if ($("journeySensorC")) {
            $("journeySensorC").disabled = !canSetC;
        }

        if ($("journeySensorB")) {
            $("journeySensorB").disabled = true;
        }

        if (!request) {
            [
                "saveSourceSensorButton",
                "markReachedButton",
                "generateABButton",
                "saveHospitalButton",
                "generateBCButton",
                "completeJourneyButton"
            ].forEach(id => setButtonState(id, false));
        }
    }

    // ========================================================
    // SELECT REQUEST
    // ========================================================

    function selectCurrentRequest() {
        const requestId =
            Number($("journeyRequest")?.value);

        state.selectedRequest =
            state.requests.find(request =>
                Number(getRequestId(request)) === requestId
            ) || null;

        populateAmbulanceDropdown(state.selectedRequest);
        updateJourneyControls(state.selectedRequest);

        if (!state.selectedRequest) {
            showMessage(
                "Select an assigned emergency request to begin."
            );
            return;
        }

        const request = state.selectedRequest;

        showMessage(
            `Request #${getRequestId(request)} loaded. ` +
            `Journey stage: ${getRequestStage(request)}. ` +
            `Incident sensor B: ${request.sensor_node}.`
        );
    }

    // ========================================================
    // LOAD JOURNEY DATA
    // ========================================================

    async function loadJourneyData() {
        try {
            showMessage(
                "Loading assigned requests, ambulances and Alameda sensors..."
            );

            const [
                requestData,
                ambulanceData,
                locationData
            ] = await Promise.all([
                api("/requests"),
                api("/ambulances"),
                api(
                    `/locations?location=${encodeURIComponent("Alameda")}`
                )
            ]);

            state.requests = requestData.requests || [];
            state.ambulances = ambulanceData.ambulances || [];
            state.sensors = locationData.sensors || [];

            fillSensorSelect($("journeySensorA"));

            populateRequestDropdown();

            if ($("journeyRequest")?.value) {
                selectCurrentRequest();

            } else {
                state.selectedRequest = null;

                populateAmbulanceDropdown(null);
                updateJourneyControls(null);

                showMessage(
                    state.requests.some(r =>
                        r.status === "ASSIGNED"
                    )
                        ? "Select an assigned request. Requests without an assigned ambulance are not shown."
                        : "No assigned emergency requests are currently available."
                );
            }

        } catch (error) {
            console.error(
                "Emergency journey loading failed:",
                error
            );

            showMessage(
                `${error.message}. Confirm that the backend is running and the emergency APIs are registered.`,
                true
            );
        }
    }

    // ========================================================
    // BUTTON EXECUTION
    // ========================================================

    async function runButton(buttonId, action) {
        const button = $(buttonId);

        if (button) button.disabled = true;

        try {
            await action();

        } catch (error) {
            console.error(
                "Emergency journey action failed:",
                error
            );

            showMessage(
                error.message || "Journey action failed.",
                true
            );

        } finally {
            if (state.selectedRequest) {
                updateJourneyControls(state.selectedRequest);
            }
        }
    }

    function requireRequest() {
        if (!state.selectedRequest) {
            throw new Error(
                "Select an assigned emergency request first."
            );
        }

        return state.selectedRequest;
    }

    // ========================================================
    // SAVE SENSOR A
    // ========================================================

    async function saveSourceSensor() {
        await runButton(
            "saveSourceSensorButton",
            async () => {
                const request = requireRequest();

                const sensorNode =
                    Number($("journeySensorA")?.value);

                if (!Number.isInteger(sensorNode)) {
                    throw new Error("Select source sensor A.");
                }

                await api(
                    `/requests/${getRequestId(request)}/source`,
                    {
                        method: "PATCH",
                        body: JSON.stringify({
                            sensor_node: sensorNode
                        })
                    }
                );

                showMessage(
                    `Source sensor A (${sensorNode}) saved for request #${getRequestId(request)}.`
                );

                await reloadAndKeepSelection(
                    getRequestId(request)
                );
            }
        );
    }

    // ========================================================
    // MARK AMBULANCE REACHED INCIDENT
    // ========================================================

    async function markReached() {
        await runButton(
            "markReachedButton",
            async () => {
                const request = requireRequest();

                await api(
                    `/requests/${getRequestId(request)}/reached`,
                    {
                        method: "PATCH"
                    }
                );

                showMessage(
                    "Arrival at incident B marked. You can now select hospital sensor C."
                );

                await reloadAndKeepSelection(
                    getRequestId(request)
                );
            }
        );
    }

    // ========================================================
    // SAVE HOSPITAL SENSOR C
    // ========================================================

    async function saveHospitalSensor() {
        await runButton(
            "saveHospitalButton",
            async () => {
                const request = requireRequest();

                const sensorNode =
                    Number($("journeySensorC")?.value);

                if (!Number.isInteger(sensorNode)) {
                    throw new Error(
                        "Select hospital destination sensor C."
                    );
                }

                await api(
                    `/requests/${getRequestId(request)}/hospital`,
                    {
                        method: "PATCH",
                        body: JSON.stringify({
                            sensor_node: sensorNode
                        })
                    }
                );

                showMessage(
                    `Hospital sensor C (${sensorNode}) saved. Transport journey started.`
                );

                await reloadAndKeepSelection(
                    getRequestId(request)
                );
            }
        );
    }

    // ========================================================
    // GENERATE ROUTE AND ETA
    // ========================================================

    async function generateFacilitation(segment, buttonId) {
        await runButton(
            buttonId,
            async () => {
                const request = requireRequest();

                const ambulanceId =
                    Number($("journeyAmbulance")?.value);

                if (!Number.isInteger(ambulanceId)) {
                    throw new Error(
                        "The assigned ambulance could not be identified."
                    );
                }

                showMessage(
                    `Generating ${
                        segment === "A_TO_B" ? "A → B" : "B → C"
                    } route, traffic forecast and ETA...`
                );

                const result = await api(
                    "/facilitate",
                    {
                        method: "POST",
                        body: JSON.stringify({
                            ambulance_id: ambulanceId,
                            request_id: Number(getRequestId(request)),
                            segment: segment,
                            normal_speed_kmh: DEFAULT_NORMAL_SPEED_KMH,
                            clearance_speed_kmh: DEFAULT_CLEARANCE_SPEED_KMH
                        })
                    }
                );

                const data = result.data
                    ? {
                        ...result.data,
                        clearance_prediction_status:
                            result.clearance_prediction_status ??
                            result.data.clearance_prediction_status,
                        integration_status:
                            result.integration_status ??
                            result.data.integration_status
                    }
                    : result;

                state.lastResult = data;

                renderFacilitationResult(data, segment);

                showMessage(
                    `${
                        segment === "A_TO_B" ? "A → B" : "B → C"
                    } facilitation generated. ` +
                    "ETA uses configured speed assumptions; clearance-based ETA is not calibrated."
                );
            }
        );
    }
        // ========================================================
    // RESULT HELPERS
    // ========================================================

    function findValue(object, paths) {
        for (const path of paths) {
            const value = path.split(".").reduce(
                (current, key) =>
                    current == null ? undefined : current[key],
                object
            );

            if (value !== undefined && value !== null) {
                return value;
            }
        }

        return null;
    }

    function formatNumber(value, digits = 2) {
        const number = Number(value);

        return Number.isFinite(number)
            ? number.toFixed(digits)
            : "--";
    }

    // ========================================================
    // DISPLAY FACILITATION RESULT
    // ========================================================

    function renderFacilitationResult(result, segment) {
        const panel = $("facilitationResults");
        if (panel) panel.style.display = "block";

        setText("resultSegment", segment === "A_TO_B"
            ? "Sensor A → Sensor B (Incident)"
            : "Sensor B (Incident) → Sensor C (Hospital)");

        const distance = findValue(result, ["route.distance_km", "eta.road_distance_km"]);
        setText("resultDistance", distance == null ? "--" : `${formatNumber(distance, 3)} km`);
        const normalEta = findValue(result, ["eta.normal_traffic.eta_minutes"]);
        const clearanceEta = findValue(result, ["eta.traffic_clearance.eta_minutes"]);
        setText("resultNormalETA", normalEta == null ? "--" : `${formatNumber(normalEta, 1)} min`);
        setText("resultClearanceETA", clearanceEta == null ? "--" : `${formatNumber(clearanceEta, 1)} min`);

        renderSensorDetails(result, segment);
        renderJourneyCharts(result);
        renderJourneyMap(result);
        panel?.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    function renderSensorDetails(result, segment) {
        const start = result.sensors?.start || {};
        const end = result.sensors?.end || {};
        const startRole = segment === "A_TO_B" ? "Sensor A — Ambulance Start" : "Sensor B — Accident Location";
        const endRole = segment === "A_TO_B" ? "Sensor B — Accident Location" : "Sensor C — Hospital Location";

        setText("journeyStartSensorTitle", startRole);
        setText("journeyEndSensorTitle", endRole);
        setText("journeyStartChartTitle", start.sensor_name || startRole);
        setText("journeyEndChartTitle", end.sensor_name || endRole);
        setText("journeyStartSensorInfo", `Node ${start.node ?? "--"} · Station ${start.station_id ?? "--"}`);
        setText("journeyEndSensorInfo", `Node ${end.node ?? "--"} · Station ${end.station_id ?? "--"}`);

        const detailsText = sensor => [
            `Sensor ID: ${sensor.node ?? "--"}`,
            `Sensor Name: ${sensor.sensor_name || "--"}`,
            `Station ID: ${sensor.station_id || "--"}`,
            `Road / Street: ${sensor.street || "--"}`,
            `Latitude: ${sensor.latitude ?? "--"}`,
            `Longitude: ${sensor.longitude ?? "--"}`
        ].join("\n");
        setText("journeyStartSensorDetails", detailsText(start));
        setText("journeyEndSensorDetails", detailsText(end));
    }

    function renderJourneyCharts(result) {
        const segmentData = result.traffic_prediction?.segment;
        const normal = segmentData?.normal_traffic;
        if (!normal) {
            showMessage("Route and ETA were generated, but historical/forecast traffic series were not returned by the API.", true);
            return;
        }
        createJourneyTrafficChart("journeyStartTrafficChart", normal.start_sensor);
        createJourneyTrafficChart("journeyEndTrafficChart", normal.end_sensor);
        const startMeta = segmentData.start || {};
        const endMeta = segmentData.end || {};
        setText("journeyStartChartTitle", startMeta.sensor_name || "Journey Start Sensor");
        setText("journeyEndChartTitle", endMeta.sensor_name || "Journey End Sensor");
        setText("journeyStartSensorInfo", `Node ${startMeta.sensor_node ?? "--"} · Station ${startMeta.station_id ?? "--"}`);
        setText("journeyEndSensorInfo", `Node ${endMeta.sensor_node ?? "--"} · Station ${endMeta.station_id ?? "--"}`);
    }

    function createJourneyTrafficChart(canvasId, sensorSeries) {
        const canvas = $(canvasId);
        if (!canvas || !window.Chart || !sensorSeries) return;
        if (state.charts[canvasId]) state.charts[canvasId].destroy();
        const historical = sensorSeries.historical || [];
        const forecast = sensorSeries.forecast || [];
        const labels = [...historical.map(point => point.time), ...forecast.map(point => point.time)];
        const historyValues = [...historical.map(point => Number(point.traffic)), ...forecast.map(() => null)];
        const forecastValues = [...historical.map(() => null), ...forecast.map(point => Number(point.traffic))];

        state.charts[canvasId] = new Chart(canvas.getContext("2d"), {
            type: "line",
            data: { labels, datasets: [
                { label: "Historical traffic", data: historyValues, borderColor: "#2563eb", backgroundColor: "rgba(37,99,235,0.08)", borderWidth: 2, pointRadius: 2, tension: 0.25, spanGaps: false },
                { label: "IGSTGNN forecast", data: forecastValues, borderColor: "#f97316", backgroundColor: "rgba(249,115,22,0.08)", borderWidth: 2, pointRadius: 2, borderDash: [5, 4], tension: 0.25, spanGaps: false }
            ] },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: "index", intersect: false },
                plugins: { legend: { display: true, position: "bottom" } },
                scales: {
                    x: { title: { display: true, text: "Time" }, ticks: { maxRotation: 45, minRotation: 0, autoSkip: true, maxTicksLimit: 10 } },
                    y: { beginAtZero: true, title: { display: true, text: "Traffic value" } }
                }
            }
        });
    }

    function renderJourneyMap(result) {
        const mapElement = $("journeyRouteMap");
        const fallback = $("journeyRouteFallback");
        if (!mapElement) return;
        if (fallback) { fallback.style.display = "none"; fallback.textContent = ""; }
        if (!window.L) {
            if (fallback) { fallback.style.display = "block"; fallback.textContent = "Map library could not be loaded. Ordered OSM route nodes: " + (result.route?.route_nodes || []).join(" → "); }
            return;
        }
        if (!state.routeMap) {
            state.routeMap = L.map(mapElement).setView([37.75, -122.25], 11);
            L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
                maxZoom: 19,
                attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            }).addTo(state.routeMap);
        }
        if (state.routeLayer) state.routeMap.removeLayer(state.routeLayer);
        if (state.markerLayer) state.routeMap.removeLayer(state.markerLayer);

        const geometry = result.route?.route_geometry_wgs84;
        const sensors = result.sensors || {};
        const markers = [];
        if (sensors.start?.latitude != null && sensors.start?.longitude != null) markers.push({ label: "Start", sensor: sensors.start });
        if (sensors.end?.latitude != null && sensors.end?.longitude != null) markers.push({ label: "Destination", sensor: sensors.end });
        const boundsPoints = [];
        if (Array.isArray(geometry) && geometry.length >= 2) {
            state.routeLayer = L.polyline(geometry, { color: "#2563eb", weight: 5, opacity: 0.85 }).addTo(state.routeMap);
            boundsPoints.push(...geometry);
        }
        state.markerLayer = L.layerGroup().addTo(state.routeMap);
        markers.forEach(item => {
            const sensor = item.sensor;
            const point = [Number(sensor.latitude), Number(sensor.longitude)];
            boundsPoints.push(point);
            L.marker(point).bindPopup(`${item.label}: ${sensor.sensor_name || "Sensor"} (Node ${sensor.node})`).addTo(state.markerLayer);
        });
        if (boundsPoints.length) {
            state.routeMap.fitBounds(L.latLngBounds(boundsPoints).pad(0.15));
            window.setTimeout(() => state.routeMap.invalidateSize(), 100);
        }
        if (!geometry || geometry.length < 2) {
            const nodes = result.route?.route_nodes || [];
            if (fallback) {
                fallback.style.display = "block";
                fallback.textContent = nodes.length
                    ? `OSM route geometry is unavailable for this sensor pair. Ordered OSM route nodes: ${nodes.join(" → ")}. Only available sensor markers are shown; no straight-line route is drawn.`
                    : "OSM route geometry was not returned. Only available sensor markers are shown.";
            }
        }
    }

    // ========================================================
    // COMPLETE EMERGENCY JOURNEY
    // ========================================================

    async function completeJourney() {
        await runButton(
            "completeJourneyButton",
            async () => {
                const request = requireRequest();

                const confirmed = window.confirm(
                    "Complete this emergency journey? This closes the request and releases the ambulance."
                );

                if (!confirmed) return;

                await api(
                    `/requests/${getRequestId(request)}/complete`,
                    {
                        method: "PATCH"
                    }
                );

                showMessage(
                    "Emergency journey completed. Ambulance has been released."
                );

                state.lastResult = null;

                if ($("facilitationResults")) {
                    $("facilitationResults").style.display = "none";
                }

                await loadJourneyData();
            }
        );
    }

    // ========================================================
    // RELOAD REQUEST
    // ========================================================

    async function reloadAndKeepSelection(requestId) {
        await loadJourneyData();

        if ($("journeyRequest")) {
            $("journeyRequest").value = String(requestId);
            selectCurrentRequest();
        }
    }

    // ========================================================
    // INITIALIZATION
    // ========================================================

    function setup() {
        if (!$("emergencyJourneyCard")) {
            return;
        }

        $("journeyRequest")?.addEventListener(
            "change",
            selectCurrentRequest
        );

        $("saveSourceSensorButton")?.addEventListener(
            "click",
            saveSourceSensor
        );

        $("markReachedButton")?.addEventListener(
            "click",
            markReached
        );

        $("saveHospitalButton")?.addEventListener(
            "click",
            saveHospitalSensor
        );

        $("generateABButton")?.addEventListener(
            "click",
            () => generateFacilitation(
                "A_TO_B",
                "generateABButton"
            )
        );

        $("generateBCButton")?.addEventListener(
            "click",
            () => generateFacilitation(
                "B_TO_C",
                "generateBCButton"
            )
        );

        $("completeJourneyButton")?.addEventListener(
            "click",
            completeJourney
        );

        loadJourneyData();
    }

    document.addEventListener(
        "DOMContentLoaded",
        setup
    );

})();