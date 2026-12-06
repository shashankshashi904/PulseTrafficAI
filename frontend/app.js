const API_BASE = "http://127.0.0.1:8000";

let trafficCharts = {};
let metadata = null;

document.addEventListener("DOMContentLoaded", async () => {

    console.log("PulseTrafficAI initialization started.");

    // Phase 1: Traffic prediction
    setDefaultDateTime();
    setupEventListeners();
    updateIncidentUI();
    await loadMetadata();

    // Phase 2: Emergency service management
    setupEmergencyEvents();
    loadEmergencyLocations();
    refreshEmergencyData();

    console.log("PulseTrafficAI initialization completed.");
});

function setDefaultDateTime() {
    const now = new Date();

    const dateInput =
        document.getElementById("predictionDate");

    const timeInput =
        document.getElementById("predictionTime");

    if (dateInput) {
        dateInput.value =
            formatDateInput(now);
    }

    if (timeInput) {
        timeInput.value =
            formatTimeInput(now);
    }
}

function formatDateInput(date) {
    const year =
        date.getFullYear();

    const month =
        String(date.getMonth() + 1)
            .padStart(2, "0");

    const day =
        String(date.getDate())
            .padStart(2, "0");

    return `${year}-${month}-${day}`;
}

function formatTimeInput(date) {
    const hours =
        String(date.getHours())
            .padStart(2, "0");

    const minutes =
        String(date.getMinutes())
            .padStart(2, "0");

    return `${hours}:${minutes}`;
}

function setupEventListeners() {
    const locationSelect =
        document.getElementById("location");

    const streetSelect =
        document.getElementById("street");

    const sensorSelect =
        document.getElementById("sensor");

    const incidentCheckbox =
        document.getElementById("incidentEnabled");

    const predictButton =
        document.getElementById("predictButton");

    const trafficTab =
    document.getElementById("trafficTab");

    const emergencyTab =
        document.getElementById("emergencyTab");


    if (locationSelect) {
        locationSelect.addEventListener(
            "change",
            loadMetadata
        );
    }

    if (streetSelect) {
        streetSelect.addEventListener(
            "change",
            populateSensors
        );
    }

    if (sensorSelect) {
        sensorSelect.addEventListener(
            "change",
            updateSelectedSensorInfo
        );
    }

    if (incidentCheckbox) {
        incidentCheckbox.addEventListener(
            "change",
            updateIncidentUI
        );
    }

    if (predictButton) {
        predictButton.addEventListener(
            "click",
            predictTraffic
        );
    }

    if (trafficTab) {
        trafficTab.addEventListener("click", () => {
            showPhase("traffic");
        });
    }

    if (emergencyTab) {
        emergencyTab.addEventListener("click", () => {
            showPhase("emergency");
        });
    }

}

function showPhase(phase) {

    const trafficSections = [
        document.querySelector(".prediction-card"),
        document.querySelector(".model-card"),
        document.getElementById("predictionResults")
    ];

    const emergencySection =
        document.getElementById("emergencySection");

    const tabs = {
        traffic: document.getElementById("trafficTab"),
        emergency: document.getElementById("emergencyTab")
    };

    // Phase 1
    trafficSections.forEach(section => {
        if (section) {
            section.style.display =
                phase === "traffic" ? "block" : "none";
        }
    });

    // Phase 2: Includes all four sections
    if (emergencySection) {
        emergencySection.style.display =
            phase === "emergency" ? "block" : "none";
    }

    // Active tab styling
    Object.entries(tabs).forEach(([key, tab]) => {
        if (tab) {
            tab.classList.toggle("active", key === phase);
        }
    });

}

function updateIncidentUI() {
    const incidentCheckbox =
        document.getElementById(
            "incidentEnabled"
        );

    const incidentWarning =
        document.getElementById(
            "incidentInfoBox"
        );

    const incidentResultBox =
        document.getElementById(
            "incidentResultBox"
        );

    const incidentEnabled =
        incidentCheckbox?.checked || false;

    /*
     * Input-area warning
     *
     * This message appears immediately when
     * incident-aware prediction is enabled.
     */
    if (incidentWarning) {
        incidentWarning.style.display =
            incidentEnabled
                ? "block"
                : "none";
    }

    /*
     * If incident mode is switched OFF,
     * remove the previous prediction's
     * incident information from the result area.
     */
    if (
        !incidentEnabled &&
        incidentResultBox
    ) {
        incidentResultBox.style.display =
            "none";
    }
}

async function loadMetadata() {
    const locationSelect =
        document.getElementById("location");

    if (!locationSelect) {
        return;
    }

    const location =
        locationSelect.value;

    try {
        setText(
            "sensorInfo",
            "Loading..."
        );

        const response =
            await fetch(
                `${API_BASE}/api/v1/metadata?location=${encodeURIComponent(location)}`
            );

        if (!response.ok) {
            throw new Error(
                `Metadata request failed: ${response.status}`
            );
        }

        metadata =
            await response.json();

        populateStreets();

    } catch (error) {
        console.error(
            "Metadata error:",
            error
        );

        showError(
            "Unable to load road and sensor information. " +
            "Make sure the FastAPI backend is running."
        );
    }
}

function populateStreets() {
    const streetSelect =
        document.getElementById("street");

    if (!streetSelect || !metadata) {
        return;
    }

    streetSelect.innerHTML = "";

    const streets =
        metadata.streets || [];

    if (streets.length === 0) {
        const option =
            document.createElement("option");

        option.value = "";

        option.textContent =
            "No roads available";

        streetSelect.appendChild(
            option
        );

        return;
    }

    streets.forEach(street => {
        const option =
            document.createElement("option");

        option.value =
            street;

        option.textContent =
            street;

        streetSelect.appendChild(
            option
        );
    });

    populateSensors();
}

function populateSensors() {
    const streetSelect =
        document.getElementById("street");

    const sensorSelect =
        document.getElementById("sensor");

    if (
        !streetSelect ||
        !sensorSelect ||
        !metadata
    ) {
        return;
    }

    const selectedStreet =
        streetSelect.value;

    sensorSelect.innerHTML = "";

    const sensors =
        (metadata.sensors || [])
            .filter(
                sensor =>
                    sensor.street ===
                    selectedStreet
            );

    if (sensors.length === 0) {
        const option =
            document.createElement("option");

        option.value = "";

        option.textContent =
            "No sensors available";

        sensorSelect.appendChild(
            option
        );

        return;
    }

    sensors.forEach(sensor => {
        const option =
            document.createElement("option");

        option.value =
            sensor.node;

        option.textContent =
            `${sensor.node} - ${sensor.name} (${sensor.station_id})`;

        sensorSelect.appendChild(
            option
        );
    });

    updateSelectedSensorInfo();
}

function updateSelectedSensorInfo() {
    const sensorSelect =
        document.getElementById("sensor");

    if (
        !sensorSelect ||
        !metadata
    ) {
        return;
    }

    const node =
        Number(
            sensorSelect.value
        );

    const sensor =
        (metadata.sensors || [])
            .find(
                item =>
                    Number(item.node) ===
                    node
            );

    if (!sensor) {
        return;
    }

    setText(
        "sensorInfo",
        `${sensor.name} | Station ${sensor.station_id}`
    );
}

async function predictTraffic() {

    /*
     * Hide the previous incident information
     * before starting a new prediction.
     *
     * This prevents old incident information
     * from remaining visible while the new
     * prediction is being generated.
     */
    const incidentResultBox =
        document.getElementById(
            "incidentResultBox"
        );

    if (incidentResultBox) {
        incidentResultBox.style.display =
            "none";
    }

    const date =
        document.getElementById(
            "predictionDate"
        )?.value;

    const time =
        document.getElementById(
            "predictionTime"
        )?.value;

    const location =
        document.getElementById(
            "location"
        )?.value;

    const street =
        document.getElementById(
            "street"
        )?.value;

    const sensor =
        document.getElementById(
            "sensor"
        )?.value;

    const incidentEnabled =
        document.getElementById(
            "incidentEnabled"
        )?.checked || false;

    if (
        !date ||
        !time ||
        !location ||
        !street ||
        !sensor
    ) {
        showError(
            "Please select Date, Time, Region, Road and Sensor."
        );

        return;
    }

    const requestBody = {
        date: date,
        time: time,
        location: location,
        street: street,
        sensor: Number(sensor),
        incident_enabled:
            incidentEnabled,
        incident_time: null,
        incident_description: null,
        incident_type: null,
        holiday: null
    };

    setPredictButtonState(true);

    hideError();

    try {
        console.log(
            "Prediction request:",
            requestBody
        );

        const response =
            await fetch(
                `${API_BASE}/api/v1/predict`,
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body:
                        JSON.stringify(
                            requestBody
                        )
                }
            );

        const result =
            await response.json();

        if (!response.ok) {
            throw new Error(
                result.detail ||
                `Prediction failed: ${response.status}`
            );
        }

        console.log(
            "Prediction response:",
            result
        );

        displayPrediction(result);

    } catch (error) {
        console.error(
            "Prediction error:",
            error
        );

        showError(
            error.message ||
            "Prediction failed."
        );

    } finally {
        setPredictButtonState(false);
    }
}

function displayPrediction(result) {
    hideError();

    const incidentEnabled =
        result.mode ===
        "Incident-Aware Traffic";

    updateIncidentResultInformation(
        result,
        incidentEnabled
    );

    setText(
        "modelName",
        result.model || "IGSTGNN"
    );

    setText(
        "modelMode",
        result.mode || "Normal Traffic"
    );

    const predictionStart =
        formatPredictionStart(
            result.prediction_start
        );

    const selectedSensor =
        result.sensors?.find(
            sensor =>
                sensor.role ===
                "selected"
        );

    if (!selectedSensor) {
        showError(
            "Selected sensor forecast was not returned."
        );

        return;
    }

    const forecastValues =
        selectedSensor.forecast.map(
            point =>
                Number(point.traffic)
        );

    const peakTraffic =
        Math.max(
            ...forecastValues
        );

    const averageTraffic =
        forecastValues.reduce(
            (sum, value) =>
                sum + value,
            0
        ) /
        forecastValues.length;

    setText(
        "selectedSensorSummary",
        `${selectedSensor.sensor_name} (${selectedSensor.station_id})`
    );

    setText(
        "peakTraffic",
        formatTrafficValue(
            peakTraffic
        )
    );

    setText(
        "averageTraffic",
        formatTrafficValue(
            averageTraffic
        )
    );

    setText(
        "trafficStatus",
        getTrafficStatus(
            peakTraffic
        )
    );

    const chartDefinitions = [
        {
            role: "previous",

            canvasId:
                "previousSensorChart",

            infoId:
                "previousSensorInfo",

            startId:
                "previousPredictionStart",

            cardId:
                "previousChartCard",

            incident: false
        },

        {
            role: "selected",

            canvasId:
                "selectedSensorChart",

            infoId:
                "selectedSensorInfo",

            startId:
                "selectedPredictionStart",

            cardId:
                "selectedChartCard",

            incident:
                incidentEnabled
        },

        {
            role: "next",

            canvasId:
                "nextSensorChart",

            infoId:
                "nextSensorInfo",

            startId:
                "nextPredictionStart",

            cardId:
                "nextChartCard",

            incident: false
        }
    ];

    chartDefinitions.forEach(
        definition => {

            const sensorData =
                result.sensors?.find(
                    sensor =>
                        sensor.role ===
                        definition.role
                );

            if (!sensorData) {
                return;
            }

            setText(
                definition.infoId,
                `Sensor ${sensorData.sensor_node} | ` +
                `Station ${sensorData.station_id}`
            );

            setText(
                definition.startId,
                predictionStart
            );

            createTrafficChart(
                definition.canvasId,
                sensorData,
                definition.incident
            );

            const card =
                document.getElementById(
                    definition.cardId
                );

            if (card) {
                card.classList.toggle(
                    "incident-active",
                    definition.incident
                );
            }
        }
    );

    populateForecastTable(
        selectedSensor
    );

    const resultsSection =
        document.getElementById(
            "predictionResults"
        );

    if (resultsSection) {

        resultsSection.style.display =
            "block";

        resultsSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });
    }
}

function updateIncidentResultInformation(
    result,
    incidentEnabled
) {
    const box =
        document.getElementById(
            "incidentResultBox"
        );

    if (!box) {
        return;
    }

    /*
     * Normal Traffic mode:
     * incident information must remain hidden.
     */
    if (!incidentEnabled) {
        box.style.display =
            "none";

        return;
    }

    const incidentInformation =
        result.incident_information;

    /*
     * Incident mode is enabled but backend
     * did not return incident information.
     */
    if (!incidentInformation) {
        box.style.display =
            "none";

        return;
    }

    /*
     * Display only the three UI fields:
     * 1. Incident Type
     * 2. Description
     * 3. Holiday
    */
    setText(
        "incidentResultType",
        incidentInformation.incident_type ||
        "Unknown"
    );

    setText(
        "incidentResultDescription",
        incidentInformation.description ||
        "Unknown"
    );

    setText(
        "incidentResultHoliday",
        incidentInformation.is_holiday
            ? "Yes"
            : "No"
    );

    box.style.display =
        "grid";
}

function createTrafficChart(
    canvasId,
    sensorData,
    incidentMode
) {
    const canvas =
        document.getElementById(
            canvasId
        );

    if (!canvas) {
        return;
    }

    if (trafficCharts[canvasId]) {
        trafficCharts[
            canvasId
        ].destroy();
    }

    const historical =
        sensorData.historical || [];

    const forecast =
        sensorData.forecast || [];

    const labels = [
        ...historical.map(
            point =>
                point.time
        ),

        ...forecast.map(
            point =>
                point.time
        )
    ];

    const historicalValues = [
        ...historical.map(
            point =>
                Number(point.traffic)
        ),

        ...Array(
            forecast.length
        ).fill(null)
    ];

    const forecastValues = [
        ...Array(
            historical.length
        ).fill(null),

        ...forecast.map(
            point =>
                Number(point.traffic)
        )
    ];

    const forecastColor =
        incidentMode
            ? "#ef4444"
            : "#f97316";

    const forecastBackground =
        incidentMode
            ? "rgba(239, 68, 68, 0.10)"
            : "rgba(249, 115, 22, 0.10)";

    trafficCharts[canvasId] =
        new Chart(
            canvas.getContext("2d"),
            {
                plugins: [
                    {
                        id:
                            "predictionStartLine",

                        afterDraw(chart) {

                            if (
                                historical.length === 0 ||
                                forecast.length === 0
                            ) {
                                return;
                            }

                            const xScale =
                                chart.scales.x;

                            const chartArea =
                                chart.chartArea;

                            if (
                                !xScale ||
                                !chartArea
                            ) {
                                return;
                            }

                            const lastHistoricalIndex =
                                historical.length - 1;

                            const firstForecastIndex =
                                historical.length;

                            const lastHistoricalX =
                                xScale.getPixelForValue(
                                    lastHistoricalIndex
                                );

                            const firstForecastX =
                                xScale.getPixelForValue(
                                    firstForecastIndex
                                );

                            const predictionStartX =
                                (
                                    lastHistoricalX +
                                    firstForecastX
                                ) / 2;

                            const ctx =
                                chart.ctx;

                            ctx.save();

                            ctx.beginPath();

                            ctx.setLineDash([
                                4,
                                4
                            ]);

                            ctx.lineWidth =
                                1.5;

                            ctx.strokeStyle =
                                "#374151";

                            ctx.moveTo(
                                predictionStartX,
                                chartArea.top
                            );

                            ctx.lineTo(
                                predictionStartX,
                                chartArea.bottom
                            );

                            ctx.stroke();

                            ctx.restore();
                        }
                    }
                ],

                type: "line",

                data: {

                    labels:
                        labels,

                    datasets: [

                        {
                            label:
                                "Historical Actual",

                            data:
                                historicalValues,

                            borderColor:
                                "#2563eb",

                            backgroundColor:
                                "rgba(37, 99, 235, 0.08)",

                            borderWidth:
                                2,

                            pointRadius:
                                2,

                            pointHoverRadius:
                                4,

                            tension:
                                0.25,

                            spanGaps:
                                false
                        },

                        {
                            label:
                                incidentMode
                                    ? "Forecast (Incident Mode)"
                                    : "Forecast (Normal Mode)",

                            data:
                                forecastValues,

                            borderColor:
                                forecastColor,

                            backgroundColor:
                                forecastBackground,

                            borderWidth:
                                2.5,

                            pointRadius:
                                2.5,

                            pointHoverRadius:
                                4,

                            tension:
                                0.25,

                            spanGaps:
                                false
                        }
                    ]
                },

                options: {

                    responsive:
                        true,

                    maintainAspectRatio:
                        false,

                    interaction: {

                        mode:
                            "index",

                        intersect:
                            false
                    },

                    plugins: {

                        legend: {

                            display:
                                false
                        },

                        tooltip: {

                            callbacks: {

                                label:
                                    function(context) {

                                        if (
                                            context.raw === null ||
                                            context.raw === undefined
                                        ) {
                                            return "";
                                        }

                                        return (
                                            `${context.dataset.label}: ` +
                                            `${Number(context.raw).toFixed(2)}`
                                        );
                                    }
                            }
                        }
                    },

                    scales: {

                        x: {

                            ticks: {

                                maxTicksLimit:
                                    7,

                                font: {
                                    size:
                                        10
                                }
                            },

                            grid: {

                                color:
                                    "rgba(148, 163, 184, 0.18)"
                            }
                        },

                        y: {

                            beginAtZero:
                                false,

                            ticks: {

                                font: {
                                    size:
                                        10
                                }
                            },

                            title: {

                                display:
                                    true,

                                text:
                                    "Traffic",

                                font: {
                                    size:
                                        10
                                }
                            },

                            grid: {

                                color:
                                    "rgba(148, 163, 184, 0.18)"
                            }
                        }
                    }
                }
            }
        );
}

function populateForecastTable(
    sensorData
) {
    const tableBody =
        document.getElementById(
            "forecastTableBody"
        );

    if (!tableBody) {
        return;
    }

    tableBody.innerHTML = "";

    (
        sensorData.forecast || []
    ).forEach(
        (point, index) => {

            const traffic =
                Number(point.traffic);

            const row =
                document.createElement(
                    "tr"
                );

            const stepCell =
                document.createElement(
                    "td"
                );

            const timeCell =
                document.createElement(
                    "td"
                );

            const trafficCell =
                document.createElement(
                    "td"
                );

            const statusCell =
                document.createElement(
                    "td"
                );

            const status =
                getTrafficStatus(
                    traffic
                );

            stepCell.textContent =
                `T+${(index + 1) * 5} min`;

            timeCell.textContent =
                point.time;

            trafficCell.textContent =
                traffic.toFixed(2);

            statusCell.textContent =
                status;

            statusCell.className =
                `status-${status
                    .toLowerCase()
                    .replace(" ", "-")}`;

            row.appendChild(
                stepCell
            );

            row.appendChild(
                timeCell
            );

            row.appendChild(
                trafficCell
            );

            row.appendChild(
                statusCell
            );

            tableBody.appendChild(
                row
            );
        }
    );
}

function getTrafficStatus(value) {
    if (value < 100) {
        return "Low";
    }

    if (value < 200) {
        return "Moderate";
    }

    if (value < 300) {
        return "High";
    }

    return "Very High";
}

function formatTrafficValue(value) {
    if (!Number.isFinite(value)) {
        return "--";
    }

    return value.toFixed(2);
}

function formatPredictionStart(value) {
    if (!value) {
        return "--";
    }

    const date =
        new Date(value);

    if (
        Number.isNaN(
            date.getTime()
        )
    ) {
        return value;
    }

    return date.toLocaleTimeString(
        [],
        {
            hour:
                "2-digit",

            minute:
                "2-digit"
        }
    );
}

function setText(
    id,
    value
) {
    const element =
        document.getElementById(id);

    if (element) {
        element.textContent =
            value;
    }
}

function setPredictButtonState(
    isLoading
) {
    const button =
        document.getElementById(
            "predictButton"
        );

    if (!button) {
        return;
    }

    button.disabled =
        isLoading;

    button.textContent =
        isLoading
            ? "Predicting..."
            : "Predict Traffic";
}

function showError(
    message
) {
    const element =
        document.getElementById(
            "errorMessage"
        );

    if (!element) {
        console.error(
            message
        );

        return;
    }

    element.textContent =
        message;

    element.style.display =
        "block";
}

function hideError() {
    const element =
        document.getElementById(
            "errorMessage"
        );

    if (element) {
        element.style.display =
            "none";
    }
}

// ============================================================
// PULSETRAFFIC AI - APPLICATION INITIALIZATION
// ============================================================

function initializePulseTrafficUI() {

    console.log("PulseTrafficAI initialization started.");

    // Initialize navigation tabs.
    setupPhaseTabs();

    // Initialize emergency management events.
    setupEmergencyEvents();

    // Load emergency data.
    loadEmergencyLocations();

    refreshEmergencyData();

    console.log("PulseTrafficAI initialization completed.");
}


// Handle both normal and already-loaded document states.
if (document.readyState === "loading") {

    document.addEventListener(
        "DOMContentLoaded",
        initializePulseTrafficUI,
        { once: true }
    );

} else {

    initializePulseTrafficUI();

}


function setupPhaseTabs() {

    const trafficTab = document.getElementById("trafficTab");
    const emergencyTab = document.getElementById("emergencyTab");
    const journeyTab = document.getElementById("journeyTab");

    const emergencySection =
        document.getElementById("emergencySection");

    const journeySection =
        document.getElementById("emergencyJourneySection");


    if (
        !trafficTab ||
        !emergencyTab ||
        !journeyTab ||
        !emergencySection ||
        !journeySection
    ) {
        console.error(
            "Navigation initialization failed. Required elements are missing.",
            {
                trafficTab,
                emergencyTab,
                journeyTab,
                emergencySection,
                journeySection
            }
        );

        return;
    }


    console.log("Initializing three-tab navigation.");


    const tabs = {
        traffic: trafficTab,
        emergency: emergencyTab,
        journey: journeyTab
    };


    function showTab(tabName) {

        const isTraffic = tabName === "traffic";
        const isEmergency = tabName === "emergency";
        const isJourney = tabName === "journey";


        document.querySelectorAll(".page-container > section")
            .forEach(section => {

                if (section.id === "emergencySection") {

                    section.style.display =
                        isEmergency ? "block" : "none";

                } else if (
                    section.id === "emergencyJourneySection"
                ) {

                    section.style.display =
                        isJourney ? "block" : "none";

                } else {

                    section.style.display =
                        isTraffic ? "" : "none";
                }
            });


        Object.entries(tabs).forEach(([name, button]) => {

            button.classList.toggle(
                "active",
                name === tabName
            );

            button.setAttribute(
                "aria-selected",
                name === tabName ? "true" : "false"
            );
        });


        console.log("Active tab:", tabName);


        if (isEmergency) {

            loadEmergencyLocations();
            refreshEmergencyData();

        } else if (isJourney) {

            refreshEmergencyData();

            window.dispatchEvent(
                new CustomEvent("pulse:journey-tab-opened")
            );
        }
    }


    trafficTab.addEventListener(
        "click",
        () => showTab("traffic")
    );

    emergencyTab.addEventListener(
        "click",
        () => showTab("emergency")
    );

    journeyTab.addEventListener(
        "click",
        () => showTab("journey")
    );


    showTab("traffic");

    console.log("Three-tab navigation initialized successfully.");
}

    function showTab(tabName) {
        const isTraffic = tabName === "traffic";
        const isEmergency = tabName === "emergency";
        const isJourney = tabName === "journey";

        document.querySelectorAll(".page-container > section")
            .forEach(section => {

                if (section.id === "emergencySection") {
                    section.style.display =
                        isEmergency ? "block" : "none";

                } else if (
                    section.id === "emergencyJourneySection"
                ) {
                    section.style.display =
                        isJourney ? "block" : "none";

                } else {
                    section.style.display =
                        isTraffic ? "" : "none";
                }
            });

        Object.entries(tabs).forEach(([name, button]) => {
            button.classList.toggle(
                "active",
                name === tabName
            );

            button.setAttribute(
                "aria-selected",
                name === tabName ? "true" : "false"
            );
        });

        if (isEmergency) {
            loadEmergencyLocations();
            refreshEmergencyData();

        } else if (isJourney) {
            refreshEmergencyData();

            window.dispatchEvent(
                new CustomEvent("pulse:journey-tab-opened")
            );
        }
    }

    trafficTab.addEventListener(
        "click",
        () => showTab("traffic")
    );

    emergencyTab.addEventListener(
        "click",
        () => showTab("emergency")
    );

    journeyTab.addEventListener(
        "click",
        () => showTab("journey")
    );

    showTab("traffic");



function setupEmergencyEvents() {
    document.getElementById("createIncidentButton")
        ?.addEventListener("click", createEmergencyRequest);

    document.getElementById("registerAmbulanceButton")
        ?.addEventListener("click", registerEmergencyAmbulance);

    document.getElementById("refreshEmergencyButton")
        ?.addEventListener("click", refreshEmergencyData);

    // Phase 2: normal traffic forecast for Sensors A, B and C.
    document.getElementById("phase2PredictionButton")
        ?.addEventListener("click", predictPhase2NormalTraffic);

    setPhase2DefaultDateTime();
}


function emergencyMessage(message, isError = false) {
    const element = document.getElementById("emergencyMessage");

    if (!element) return;

    element.textContent = message;
    element.className = isError
        ? "emergency-message error"
        : "emergency-message success";

    element.style.display = "block";
}


async function emergencyApi(path, options = {}) {
    const response = await fetch(`${API_BASE}/api/v1/emergency${path}`, {
        ...options,
        headers: {
            "Content-Type": "application/json",
            ...(options.headers || {})
        }
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
        throw new Error(
            data.detail || `Request failed (${response.status})`
        );
    }

    return data;
}


async function loadEmergencyLocations() {
    const select = document.getElementById("emSensor");

    if (!select) return;

    try {
        const data = await emergencyApi(
            `/locations?location=${encodeURIComponent(
                document.getElementById("emLocation").value
            )}`
        );

        select.innerHTML = "";

        data.sensors.forEach(sensor => {
            const option = document.createElement("option");

            option.value = sensor.node;
            option.textContent =
                `${sensor.node} - ${sensor.name} ` +
                `(${sensor.station_id || sensor.node})`;

            select.appendChild(option);
        });

        if (data.sensors.length === 0) {
            select.innerHTML = '<option value="">No sensors available</option>';
        }

    } catch (error) {
        select.innerHTML = '<option value="">Unable to load sensors</option>';
        emergencyMessage(error.message, true);
    }
}


async function createEmergencyRequest() {
    const description =
        document.getElementById("emDescription").value.trim();

    const sensorValue =
        document.getElementById("emSensor").value;

    if (!description || !sensorValue) {
        emergencyMessage(
            "Enter an incident description and select a sensor location.",
            true
        );
        return;
    }

    const button = document.getElementById("createIncidentButton");
    button.disabled = true;

    try {
        const result = await emergencyApi("/requests", {
            method: "POST",
            body: JSON.stringify({
                incident_type:
                    document.getElementById("emIncidentType").value,
                description,
                severity:
                    document.getElementById("emSeverity").value,
                location:
                    document.getElementById("emLocation").value,
                sensor_node: Number(sensorValue)
            })
        });

        emergencyMessage(
            `Emergency request #${result.request_id} created. ` +
            `Status: ${result.status}.`
        );

        document.getElementById("emDescription").value = "";

        await refreshEmergencyData();

    } catch (error) {
        emergencyMessage(error.message, true);
    } finally {
        button.disabled = false;
    }
}


async function registerEmergencyAmbulance() {
    const driverName =
        document.getElementById("emDriverName").value.trim();

    const vehicleNumber =
        document.getElementById("emVehicleNumber").value.trim();

    const phone =
        document.getElementById("emPhone").value.trim();

    if (!driverName || !vehicleNumber) {
        emergencyMessage(
            "Enter the driver name and vehicle number.",
            true
        );
        return;
    }

    const button =
        document.getElementById("registerAmbulanceButton");

    button.disabled = true;

    try {
        const result = await emergencyApi("/ambulances", {
            method: "POST",
            body: JSON.stringify({
                driver_name: driverName,
                vehicle_number: vehicleNumber,
                phone: phone || null
            })
        });

        emergencyMessage(
            `Ambulance ${result.vehicle_number} registered. Duty is OFF.`
        );

        document.getElementById("emDriverName").value = "";
        document.getElementById("emVehicleNumber").value = "";
        document.getElementById("emPhone").value = "";

        await refreshEmergencyData();

    } catch (error) {
        emergencyMessage(error.message, true);
    } finally {
        button.disabled = false;
    }
}


async function toggleAmbulanceDuty(ambulanceId, currentStatus) {
    const dutyOn = currentStatus !== "ON";

    try {
        await emergencyApi(
            `/ambulances/${ambulanceId}/duty?duty_on=${dutyOn}`,
            { method: "PATCH" }
        );

        emergencyMessage(
            `Ambulance #${ambulanceId} duty is now ${dutyOn ? "ON" : "OFF"}.`
        );

        await refreshEmergencyData();

    } catch (error) {
        emergencyMessage(error.message, true);
    }
}


async function acceptEmergencyRequest(requestId, ambulanceId) {
    try {
        const result = await emergencyApi(
            `/requests/${requestId}/accept?ambulance_id=${ambulanceId}`,
            { method: "POST" }
        );

        emergencyMessage(
            `Request #${result.request_id} assigned to ambulance #${result.ambulance_id}.`
        );

        await refreshEmergencyData();

    } catch (error) {
        emergencyMessage(error.message, true);
    }
}


async function refreshEmergencyData() {
    try {
        const [requestData, ambulanceData] = await Promise.all([
            emergencyApi("/requests"),
            emergencyApi("/ambulances")
        ]);

        window.emergencyAmbulances = ambulanceData.ambulances || [];

        renderEmergencyRequests(requestData.requests || []);
        renderEmergencyAmbulances(window.emergencyAmbulances);

    } catch (error) {
        emergencyMessage(error.message, true);
    }
}


function renderEmergencyAmbulances(ambulances) {
    const tbody = document.getElementById("ambulanceTableBody");

    if (!tbody) return;

    tbody.replaceChildren();

    if (ambulances.length === 0) {
        const row = tbody.insertRow();
        const cell = row.insertCell();

        cell.colSpan = 5;
        cell.textContent = "No ambulances registered yet.";
        return;
    }

    ambulances.forEach(ambulance => {
        const row = tbody.insertRow();

        [
            ambulance.id,
            ambulance.driver_name,
            ambulance.vehicle_number,
            ambulance.duty_status
        ].forEach(value => {
            row.insertCell().textContent = value ?? "--";
        });

        const actionCell = row.insertCell();

        if (ambulance.duty_status === "BUSY") {

            actionCell.textContent = "Handling Emergency";

        } else {

            const button = document.createElement("button");

            button.type = "button";
            button.className = "small-action-button";

            button.textContent =
                ambulance.duty_status === "ON"
                    ? "Switch OFF"
                    : "Switch ON";

            button.addEventListener("click", () => {
                toggleAmbulanceDuty(
                    ambulance.id,
                    ambulance.duty_status
                );
            });

            actionCell.appendChild(button);
        }
    });
}


function renderEmergencyRequests(requests) {
    const tbody = document.getElementById("emergencyRequestsBody");

    if (!tbody) return;

    tbody.replaceChildren();

    if (requests.length === 0) {
        const row = tbody.insertRow();
        const cell = row.insertCell();

        cell.colSpan = 7;
        cell.textContent = "No emergency requests yet.";
        return;
    }

    requests.forEach(request => {
        const row = tbody.insertRow();

        [
            request.id,
            request.incident_type,
            request.severity,
            `${request.location} / Sensor ${request.sensor_node}`,
            request.status,
            request.assigned_ambulance_id
                ? `Ambulance #${request.assigned_ambulance_id}`
                : "--"
        ].forEach(value => {
            row.insertCell().textContent = value ?? "--";
        });

        const actionCell = row.insertCell();

        if (request.status === "PENDING") {
            const select = document.createElement("select");
            select.setAttribute("aria-label", "Available ambulance");

            const availableAmbulances = window.emergencyAmbulances || [];

            availableAmbulances
                .filter(ambulance => ambulance.duty_status === "ON")
                .forEach(ambulance => {
                    const option = document.createElement("option");

                    option.value = ambulance.id;
                    option.textContent =
                        `#${ambulance.id} ${ambulance.vehicle_number}`;

                    select.appendChild(option);
                });

            const button = document.createElement("button");

            button.type = "button";
            button.className = "small-action-button";
            button.textContent = "Accept";

            button.disabled = select.options.length === 0;

            button.addEventListener("click", () => {
                acceptEmergencyRequest(
                    request.id,
                    Number(select.value)
                );
            });

            actionCell.append(select, button);

        } else {
            actionCell.textContent = "Assigned";
        }
    });
}

// ============================================================
// PHASE 2: NORMAL TRAFFIC PREDICTION
// ============================================================

let phase2NormalTrafficChart = null;


// ------------------------------------------------------------
// 1. DEFAULT DATE AND TIME
// ------------------------------------------------------------

function setPhase2DefaultDateTime() {

    const now = new Date();

    const dateInput =
        document.getElementById("phase2PredictionDate");

    const timeInput =
        document.getElementById("phase2PredictionTime");

    if (dateInput) {
        dateInput.value = formatDateInput(now);
    }

    if (timeInput) {
        timeInput.value = formatTimeInput(now);
    }
}


// ------------------------------------------------------------
// 2. NORMAL TRAFFIC PREDICTION API
// ------------------------------------------------------------

async function predictPhase2NormalTraffic() {

    const date =
        document.getElementById("phase2PredictionDate")?.value;

    const time =
        document.getElementById("phase2PredictionTime")?.value;

    const location =
        document.getElementById("phase2Location")?.value;

    const sensorA =
        document.getElementById("phase2SensorA")?.value;

    const sensorB =
        document.getElementById("phase2SensorB")?.value;

    const sensorC =
        document.getElementById("phase2SensorC")?.value;

    if (
        !date ||
        !time ||
        !location ||
        sensorA === "" ||
        sensorB === "" ||
        sensorC === ""
    ) {
        phase2PredictionMessage(
            "Please provide the date, time, region and all three sensor IDs.",
            true
        );

        return;
    }

    const nodeA = Number(sensorA);
    const nodeB = Number(sensorB);
    const nodeC = Number(sensorC);

    if (
        !Number.isInteger(nodeA) ||
        !Number.isInteger(nodeB) ||
        !Number.isInteger(nodeC) ||
        nodeA < 0 ||
        nodeB < 0 ||
        nodeC < 0
    ) {
        phase2PredictionMessage(
            "Sensor IDs must be valid non-negative integers.",
            true
        );

        return;
    }

    if (
        nodeA === nodeB ||
        nodeA === nodeC ||
        nodeB === nodeC
    ) {
        phase2PredictionMessage(
            "Please select three different sensor IDs.",
            true
        );

        return;
    }

    const requestBody = {
        location: location,
        prediction_date: date,
        prediction_time: time,
        sensor_a: nodeA,
        sensor_b: nodeB,
        sensor_c: nodeC
    };

    const button =
        document.getElementById("phase2PredictionButton");

    if (button) {
        button.disabled = true;
        button.textContent = "Generating Forecast...";
    }

    phase2PredictionMessage(
        "Generating normal traffic predictions for Sensors A, B and C...",
        false
    );

    console.log(
        "Phase 2 prediction request:",
        requestBody
    );

    try {

        const response = await fetch(
            `${API_BASE}/api/v1/emergency/predict-traffic`,
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(requestBody)
            }
        );

        const result =
            await response.json().catch(() => ({}));

        if (!response.ok) {

            throw new Error(
                result.detail ||
                result.message ||
                `Prediction failed with status ${response.status}`
            );
        }

        console.log(
            "Phase 2 prediction response:",
            result
        );

        if (
            result.success === false
        ) {
            throw new Error(
                result.message ||
                "Backend prediction was unsuccessful."
            );
        }

        const predictionData =
            result.data ?? result;

        const sensorData =
            extractPhase2SensorData(predictionData);

        validatePhase2Forecasts(sensorData);

        displayPhase2NormalTraffic(
            sensorData,
            date,
            time
        );

        phase2PredictionMessage(
            "Normal traffic forecast generated successfully for all three sensors.",
            false
        );

    } catch (error) {

        console.error(
            "Phase 2 prediction error:",
            error
        );

        phase2PredictionMessage(
            error.message ||
            "Unable to generate normal traffic prediction.",
            true
        );

    } finally {

        if (button) {
            button.disabled = false;
            button.textContent =
                "Generate Normal Traffic Forecast";
        }
    }
}


// ------------------------------------------------------------
// 3. EXTRACT SENSOR FORECAST DATA
// ------------------------------------------------------------

function extractPhase2SensorData(data) {

    /*
     * Supports the common response structures:
     *
     * data.sensor_a
     * data.sensor_b
     * data.sensor_c
     *
     * OR
     *
     * data.sensors = {
     *     A: {...},
     *     B: {...},
     *     C: {...}
     * }
     *
     * OR an array of sensor objects with role values.
     */

    let sensorA =
        data.sensor_a ??
        data.sensors?.A ??
        data.sensors?.a;

    let sensorB =
        data.sensor_b ??
        data.sensors?.B ??
        data.sensors?.b;

    let sensorC =
        data.sensor_c ??
        data.sensors?.C ??
        data.sensors?.c;

    if (Array.isArray(data.sensors)) {

        sensorA ??= data.sensors.find(
            sensor =>
                ["A", "sensor_a", "a"].includes(
                    String(sensor.role || "").toLowerCase()
                ) ||
                sensor.role === "A"
        );

        sensorB ??= data.sensors.find(
            sensor =>
                ["B", "sensor_b", "b"].includes(
                    String(sensor.role || "").toLowerCase()
                ) ||
                sensor.role === "B"
        );

        sensorC ??= data.sensors.find(
            sensor =>
                ["C", "sensor_c", "c"].includes(
                    String(sensor.role || "").toLowerCase()
                ) ||
                sensor.role === "C"
        );
    }

    /*
     * Also support direct forecast arrays.
     */

    return {
        A: normalizePhase2Forecast(sensorA, "A"),
        B: normalizePhase2Forecast(sensorB, "B"),
        C: normalizePhase2Forecast(sensorC, "C"),

        predictionStart:
            data.prediction_start || null,

        metadata:
            data
    };
}


// ------------------------------------------------------------
// 4. NORMALIZE FORECAST STRUCTURE
// ------------------------------------------------------------

function normalizePhase2Forecast(sensor, sensorName) {

    if (!sensor) {
        throw new Error(
            `Forecast data for Sensor ${sensorName} is missing.`
        );
    }

    const forecast =
        Array.isArray(sensor)
            ? sensor
            : (
                sensor.forecast ||
                sensor.predictions ||
                sensor.values ||
                []
            );

    if (!Array.isArray(forecast) || forecast.length === 0) {

        throw new Error(
            `No forecast values returned for Sensor ${sensorName}.`
        );
    }

    return forecast.map((point, index) => {

        const traffic =
            typeof point === "number"
                ? point
                : Number(
                    point.traffic ??
                    point.predicted_traffic ??
                    point.value ??
                    point.prediction
                );

        if (!Number.isFinite(traffic)) {

            throw new Error(
                `Invalid traffic value at Sensor ${sensorName}, forecast step ${index + 1}.`
            );
        }

        return {
            time:
                point.time ||
                point.timestamp ||
                null,

            traffic:
                traffic
        };
    });
}


// ------------------------------------------------------------
// 5. VALIDATE FORECASTS
// ------------------------------------------------------------

function validatePhase2Forecasts(sensorData) {

    const forecastA = sensorData.A;
    const forecastB = sensorData.B;
    const forecastC = sensorData.C;

    if (
        forecastA.length !== 12 ||
        forecastB.length !== 12 ||
        forecastC.length !== 12
    ) {
        throw new Error(
            "Expected 12 forecast points for each sensor. " +
            "Please verify the backend prediction response."
        );
    }
}


// ------------------------------------------------------------
// 6. DISPLAY NORMAL TRAFFIC RESULTS
// ------------------------------------------------------------

function displayPhase2NormalTraffic(
    sensorData,
    date,
    time
) {

    const results =
        document.getElementById(
            "phase2NormalTrafficResults"
        );

    if (!results) {
        throw new Error(
            "Phase 2 result section was not found in index.html."
        );
    }

    const labels =
        sensorData.A.map((point, index) => {

            if (point.time) {
                return point.time;
            }

            const forecastDate =
                new Date(`${date}T${time}:00`);

            forecastDate.setMinutes(
                forecastDate.getMinutes() + (index + 1) * 5
            );

            return forecastDate.toLocaleTimeString(
                [],
                {
                    hour: "2-digit",
                    minute: "2-digit"
                }
            );
        });

    createPhase2NormalTrafficChart(
        labels,
        sensorData
    );

    populatePhase2NormalTrafficTable(
        labels,
        sensorData
    );

    results.style.display = "block";

    results.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}


// ------------------------------------------------------------
// 7. COMBINED NORMAL TRAFFIC GRAPH
// ------------------------------------------------------------

function createPhase2NormalTrafficChart(
    labels,
    sensorData
) {

    const canvas =
        document.getElementById(
            "phase2NormalTrafficChart"
        );

    if (!canvas) {
        throw new Error(
            "Phase 2 chart canvas was not found."
        );
    }

    if (typeof Chart === "undefined") {
        throw new Error(
            "Chart.js is not loaded. Check the Chart.js script in index.html."
        );
    }

    if (phase2NormalTrafficChart) {
        phase2NormalTrafficChart.destroy();
        phase2NormalTrafficChart = null;
    }

    phase2NormalTrafficChart =
        new Chart(
            canvas.getContext("2d"),
            {
                type: "line",

                data: {

                    labels: labels,

                    datasets: [

                        {
                            label: "Sensor A - Ambulance Start",

                            data:
                                sensorData.A.map(
                                    point => point.traffic
                                ),

                            borderColor: "#2563eb",

                            backgroundColor:
                                "rgba(37, 99, 235, 0.10)",

                            borderWidth: 2.5,

                            pointRadius: 4,

                            pointHoverRadius: 6,

                            tension: 0.25
                        },

                        {
                            label: "Sensor B - Accident Location",

                            data:
                                sensorData.B.map(
                                    point => point.traffic
                                ),

                            borderColor: "#ef4444",

                            backgroundColor:
                                "rgba(239, 68, 68, 0.10)",

                            borderWidth: 2.5,

                            pointRadius: 4,

                            pointHoverRadius: 6,

                            tension: 0.25
                        },

                        {
                            label: "Sensor C - Hospital Location",

                            data:
                                sensorData.C.map(
                                    point => point.traffic
                                ),

                            borderColor: "#16a34a",

                            backgroundColor:
                                "rgba(22, 163, 74, 0.10)",

                            borderWidth: 2.5,

                            pointRadius: 4,

                            pointHoverRadius: 6,

                            tension: 0.25
                        }
                    ]
                },

                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    interaction: {
                        mode: "index",
                        intersect: false
                    },

                    plugins: {

                        legend: {
                            display: true,
                            position: "bottom"
                        },

                        tooltip: {

                            callbacks: {

                                label: function(context) {

                                    return (
                                        `${context.dataset.label}: ` +
                                        `${Number(context.raw).toFixed(2)}`
                                    );
                                }
                            }
                        }
                    },

                    scales: {

                        x: {

                            title: {
                                display: true,
                                text: "Forecast Time"
                            },

                            ticks: {
                                maxTicksLimit: 12
                            }
                        },

                        y: {

                            title: {
                                display: true,
                                text: "Predicted Traffic"
                            },

                            beginAtZero: false
                        }
                    }
                }
            }
        );
}


// ------------------------------------------------------------
// 8. PHASE 2 FORECAST TABLE
// ------------------------------------------------------------

function populatePhase2NormalTrafficTable(
    labels,
    sensorData
) {

    const tbody =
        document.getElementById(
            "phase2NormalTrafficTableBody"
        );

    if (!tbody) {
        return;
    }

    tbody.innerHTML = "";

    for (
        let index = 0;
        index < sensorData.A.length;
        index++
    ) {

        const row =
            document.createElement("tr");

        const stepCell =
            document.createElement("td");

        const timeCell =
            document.createElement("td");

        const sensorACell =
            document.createElement("td");

        const sensorBCell =
            document.createElement("td");

        const sensorCCell =
            document.createElement("td");

        stepCell.textContent =
            `T+${(index + 1) * 5} min`;

        timeCell.textContent =
            labels[index];

        sensorACell.textContent =
            sensorData.A[index].traffic.toFixed(2);

        sensorBCell.textContent =
            sensorData.B[index].traffic.toFixed(2);

        sensorCCell.textContent =
            sensorData.C[index].traffic.toFixed(2);

        row.append(
            stepCell,
            timeCell,
            sensorACell,
            sensorBCell,
            sensorCCell
        );

        tbody.appendChild(row);
    }
}


// ------------------------------------------------------------
// 9. PHASE 2 STATUS AND ERROR MESSAGE
// ------------------------------------------------------------

function phase2PredictionMessage(
    message,
    isError = false
) {

    const element =
        document.getElementById(
            "phase2PredictionMessage"
        );

    if (!element) {
        console.error(message);
        return;
    }

    element.textContent = message;

    element.className =
        isError
            ? "emergency-message error"
            : "emergency-message success";

    element.style.display = "block";
}


// ============================================================
// END OF PHASE 2 NORMAL TRAFFIC PREDICTION
// ============================================================