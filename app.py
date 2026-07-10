import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# Set page config
st.set_page_config(
    page_title="Superstore Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS for a premium dark theme look
st.markdown("""
<style>
    /* Main Background & Font */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    
    /* Metrics panel (Glassmorphism card) */
    div[data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 700 !important;
        color: #38bdf8 !important;
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600 !important;
        color: #94a3b8 !important;
    }
    
    /* Title colors */
    h1, h2, h3 {
        color: #38bdf8 !important;
        font-weight: 700 !important;
    }
    
    /* Card borders */
    .css-1r6g72d {
        background-color: #1f2937 !important;
        border-radius: 12px !important;
        padding: 20px !important;
        border: 1px solid #374151 !important;
    }
    
    /* Style tables */
    .dataframe {
        background-color: #111827 !important;
        color: #f1f5f9 !important;
        border: 1px solid #374151 !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load data safely
@st.cache_data
def load_data():
    df = pd.read_csv('train.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y')
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    return df

# Main Title
st.title("Superstore Analytics & Forecasting Suite")
st.markdown("Interactive business intelligence, demand forecasting, anomaly detection, and customer segmentation.")

# Load datasets
try:
    df_raw = load_data()
    df_weekly = pd.read_csv('outputs/weekly_sales.csv')
    df_monthly = pd.read_csv('outputs/monthly_sales.csv')
    df_comparison = pd.read_csv('outputs/model_comparison.csv')
    df_seg_forecasts = pd.read_csv('outputs/segment_forecasts.csv')
    df_anoms = pd.read_csv('outputs/weekly_anomalies.csv')
    df_clusters = pd.read_csv('outputs/product_clusters.csv')
except Exception as e:
    st.error(f"Error loading project outputs. Please verify that the analysis notebook was executed and generated all files in the `outputs/` folder. Details: {e}")
    st.stop()

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", [
    "Sales Overview Dashboard", 
    "Forecast Explorer", 
    "Anomaly Report", 
    "Product Demand Segments"
])

st.sidebar.markdown("---")
st.sidebar.info("Designed for Supply Chain & Finance Executive Reviews. Powered by Prophet & K-Means.")

# =====================================================================
# PAGE 1: Sales Overview Dashboard
# =====================================================================
if page == "Sales Overview Dashboard":
    st.header("Executive Sales Dashboard")
    
    # Filters
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        years = sorted(df_raw['Year'].unique())
        selected_years = st.multiselect("Select Years:", years, default=years)
    with col_f2:
        regions = sorted(df_raw['Region'].unique())
        selected_regions = st.multiselect("Select Regions:", regions, default=regions)
    with col_f3:
        categories = sorted(df_raw['Category'].unique())
        selected_categories = st.multiselect("Select Categories:", categories, default=categories)
        
    # Apply filters
    filtered_df = df_raw[
        (df_raw['Year'].isin(selected_years)) &
        (df_raw['Region'].isin(selected_regions)) &
        (df_raw['Category'].isin(selected_categories))
    ]
    
    if filtered_df.empty:
        st.warning("No data matches the selected filters.")
    else:
        # Key Metrics
        total_sales = filtered_df['Sales'].sum()
        total_orders = filtered_df['Order ID'].nunique()
        aov = filtered_df.groupby('Order ID')['Sales'].sum().mean()
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Revenue", f"${total_sales:,.2f}")
        m2.metric("Total Orders", f"{total_orders:,}")
        m3.metric("Average Order Value (AOV)", f"${aov:,.2f}")
        
        st.markdown("---")
        
        # Charts
        c1, c2 = st.columns(2)
        
        with c1:
            st.subheader("Total Sales by Year")
            yearly_data = filtered_df.groupby('Year')['Sales'].sum().reset_index()
            fig_year = px.bar(
                yearly_data, x='Year', y='Sales',
                labels={'Sales': 'Sales ($)'},
                color_discrete_sequence=['#38bdf8']
            )
            fig_year.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9',
                xaxis=dict(type='category', gridcolor='#334155'),
                yaxis=dict(gridcolor='#334155')
            )
            st.plotly_chart(fig_year, use_container_width=True)
            
        with c2:
            st.subheader("Monthly Sales Trend")
            monthly_trend = filtered_df.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
            # Construct date
            monthly_trend['Date'] = pd.to_datetime(monthly_trend[['Year', 'Month']].assign(Day=1))
            fig_trend = px.line(
                monthly_trend, x='Date', y='Sales',
                labels={'Sales': 'Sales ($)'},
                color_discrete_sequence=['#81b29a']
            )
            fig_trend.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9',
                xaxis=dict(gridcolor='#334155'),
                yaxis=dict(gridcolor='#334155')
            )
            st.plotly_chart(fig_trend, use_container_width=True)
            
        c3, c4 = st.columns(2)
        with c3:
            st.subheader("Revenue Contribution by Category")
            fig_pie_cat = px.pie(
                filtered_df, values='Sales', names='Category',
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_pie_cat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9'
            )
            st.plotly_chart(fig_pie_cat, use_container_width=True)
            
        with c4:
            st.subheader("Revenue Contribution by Region")
            fig_pie_reg = px.pie(
                filtered_df, values='Sales', names='Region',
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig_pie_reg.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9'
            )
            st.plotly_chart(fig_pie_reg, use_container_width=True)

# =====================================================================
# PAGE 2: Forecast Explorer
# =====================================================================
elif page == "Forecast Explorer":
    st.header("Prophet Segment Forecasting Explorer")
    st.markdown("Review future sales expectations and metrics by Product Category or Geographical Region.")
    
    # User selectors
    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        seg_type = st.radio("Select Segment Type:", ["Category", "Region"])
    with col_sel2:
        if seg_type == "Category":
            options = ["Furniture Category", "Technology Category", "Office Supplies Category"]
        else:
            options = ["West Region", "East Region"]
        selected_seg = st.selectbox("Select Segment Option:", options)
        
    horizon = st.slider("Select Forecast Horizon (Months):", min_value=1, max_value=3, value=3)
    
    st.markdown("---")
    
    # Filter forecast CSV
    seg_data = df_seg_forecasts[df_seg_forecasts['Segment'] == selected_seg].copy()
    seg_data['ds'] = pd.to_datetime(seg_data['ds'])
    
    # Reconstruct history for this segment
    if "Category" in selected_seg:
        cat_val = selected_seg.replace(" Category", "")
        hist_df = df_raw[df_raw['Category'] == cat_val]
    else:
        reg_val = selected_seg.replace(" Region", "")
        hist_df = df_raw[df_raw['Region'] == reg_val]
        
    hist_monthly = hist_df.groupby('Order Date')['Sales'].sum().reset_index().set_index('Order Date').resample('ME').sum().reset_index()
    hist_monthly = hist_monthly.rename(columns={'Order Date': 'ds', 'Sales': 'y'})
    
    # Filter predictions based on selected horizon
    pred_df = seg_data.iloc[:horizon].copy()
    
    # Combine historical and predictions for visualization
    fig_fore = go.Figure()
    
    # Plot history (last 18 months for readability)
    hist_plot = hist_monthly.tail(18)
    fig_fore.add_trace(go.Scatter(
        x=hist_plot['ds'], y=hist_plot['y'],
        mode='lines+markers',
        name='Historical Sales',
        line=dict(color='#38bdf8', width=2.5)
    ))
    
    # Connect history to forecast
    connect_date = hist_plot['ds'].iloc[-1]
    connect_val = hist_plot['y'].iloc[-1]
    
    pred_x = [connect_date] + pred_df['ds'].tolist()
    pred_y = [connect_val] + pred_df['yhat'].tolist()
    pred_lower = [connect_val] + pred_df['yhat_lower'].tolist()
    pred_upper = [connect_val] + pred_df['yhat_upper'].tolist()
    
    # Plot forecast
    fig_fore.add_trace(go.Scatter(
        x=pred_x, y=pred_y,
        mode='lines+markers',
        name='Forecasted Sales',
        line=dict(color='#81b29a', width=2.5, dash='dash')
    ))
    
    # Shading confidence range
    fig_fore.add_trace(go.Scatter(
        x=pred_x + pred_x[::-1],
        y=pred_upper + pred_lower[::-1],
        fill='toself',
        fillcolor='rgba(129, 178, 154, 0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        showlegend=True,
        name="95% Confidence Interval"
    ))
    
    fig_fore.update_layout(
        title=f"Prophet 3-Month Ahead Sales Forecast for {selected_seg}",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#f1f5f9',
        xaxis=dict(gridcolor='#334155'),
        yaxis=dict(gridcolor='#334155'),
        legend=dict(x=0.01, y=0.99)
    )
    
    st.plotly_chart(fig_fore, use_container_width=True)
    
    # Show overall model metrics
    st.markdown("### Prophet Model Accuracy Metrics (Overall Sales)")
    
    # Display overall metrics
    prophet_metrics = df_comparison[df_comparison['Model'] == 'Prophet'].iloc[0]
    
    c_m1, c_m2, c_m3 = st.columns(3)
    c_m1.metric("Mean Absolute Error (MAE)", f"${float(prophet_metrics['MAE']):,.2f}")
    c_m2.metric("Root Mean Squared Error (RMSE)", f"${float(prophet_metrics['RMSE']):,.2f}")
    c_m3.metric("Mean Absolute Percentage Error (MAPE)", f"{prophet_metrics['MAPE']}")

# =====================================================================
# PAGE 3: Anomaly Report
# =====================================================================
elif page == "Anomaly Report":
    st.header("Weekly Sales Anomaly Detection Report")
    st.markdown("We run Isolation Forest (ML-based) and Z-Score (rolling statistics) anomaly detection systems at the **weekly** sales level.")
    
    # Recreate the interactive chart from CSV
    df_anoms['Order Date'] = pd.to_datetime(df_anoms['Order Date'])
    
    fig_anom = go.Figure()
    
    # Plot weekly sales
    fig_anom.add_trace(go.Scatter(
        x=df_anoms['Order Date'], y=df_anoms['Sales'],
        mode='lines',
        name='Weekly Sales',
        line=dict(color='#94a3b8', width=1.5)
    ))
    
    # Plot Isolation Forest anomalies
    iso_anom_df = df_anoms[df_anoms['Iso_Anomaly'] == 1]
    fig_anom.add_trace(go.Scatter(
        x=iso_anom_df['Order Date'], y=iso_anom_df['Sales'],
        mode='markers',
        name='Isolation Forest Anomaly (contamination = 5%)',
        marker=dict(color='#e76f51', size=10, symbol='circle')
    ))
    
    # Plot Z-Score anomalies
    z_anom_df = df_anoms[df_anoms['Z_Anomaly'] == 1]
    fig_anom.add_trace(go.Scatter(
        x=z_anom_df['Order Date'], y=z_anom_df['Sales'],
        mode='markers',
        name='Z-Score Anomaly (|Z| > 2)',
        marker=dict(color='#e9c46a', size=8, symbol='x')
    ))
    
    fig_anom.update_layout(
        title="Interactive Weekly Sales Anomalies Timeline",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#f1f5f9',
        xaxis=dict(gridcolor='#334155'),
        yaxis=dict(gridcolor='#334155'),
        legend=dict(x=0.01, y=0.99)
    )
    
    st.plotly_chart(fig_anom, use_container_width=True)
    
    # List anomalies in table
    st.subheader("Detailed Anomaly Report Table")
    st.markdown("Below are the weeks where either Isolation Forest or Z-Score flagged an anomaly, with a potential real-world explanation.")
    
    anom_list_df = df_anoms[(df_anoms['Iso_Anomaly'] == 1) | (df_anoms['Z_Anomaly'] == 1)].copy()
    anom_list_df = anom_list_df.sort_values(by='Order Date', ascending=False)
    
    # Add real-world explanation mapping
    def explain_anomaly(row):
        date = row['Order Date']
        sales = row['Sales']
        month = date.month
        year = date.year
        if sales > 50000:
            if month == 11:
                return f"Black Friday / Thanksgiving high-volume promotional sales spike ({year})"
            elif month == 12:
                return f"Christmas / Year-end inventory clearance sales spike ({year})"
            elif month == 9:
                return f"Q3 end of quarter bulk-ordering and back-to-school promotional spike ({year})"
            else:
                return f"Unusual large-scale commercial client bulk-purchase spike ({year})"
        elif sales < 3000:
            if month in [1, 2]:
                return f"Post-holiday winter seasonal drop, typical retail winter lull ({year})"
            else:
                return f"Unusual weekly delivery disruptions or inventory stockout dip ({year})"
        else:
            return "Moderate outlier. Likely due to local promotional activity."
            
    anom_list_df['Probable Explanation'] = anom_list_df.apply(explain_anomaly, axis=1)
    
    # Format table for display
    display_cols = ['Order Date', 'Sales', 'Iso_Anomaly', 'Z_Anomaly', 'Probable Explanation']
    formatted_table = anom_list_df[display_cols].rename(columns={
        'Order Date': 'Week Commencing',
        'Sales': 'Weekly Sales ($)',
        'Iso_Anomaly': 'Isolation Forest Flag',
        'Z_Anomaly': 'Z-Score Flag'
    })
    
    # Format currency
    formatted_table['Weekly Sales ($)'] = formatted_table['Weekly Sales ($)'].map(lambda x: f"${x:,.2f}")
    formatted_table['Isolation Forest Flag'] = formatted_table['Isolation Forest Flag'].map(lambda x: "🚨 Anomalous" if x == 1 else "Normal")
    formatted_table['Z-Score Flag'] = formatted_table['Z-Score Flag'].map(lambda x: "🚨 Outlier" if x == 1 else "Normal")
    
    st.dataframe(formatted_table, use_container_width=True)

# =====================================================================
# PAGE 4: Product Demand Segments
# =====================================================================
elif page == "Product Demand Segments":
    st.header("Product Sub-Category Demand Segments")
    st.markdown("We run K-Means clustering (scaled using standard deviation) on four features: Total Sales, Volatility, YoY Growth Rate, and Average Order Value (AOV). Features are projected into 2D space using PCA.")
    
    # Plot PCA clusters
    fig_clust = px.scatter(
        df_clusters, x='PCA_1', y='PCA_2',
        color='Cluster_Label',
        hover_data=['Sub-Category', 'Total_Sales', 'Volatility', 'AOV', 'YoY_Growth'],
        text='Sub-Category',
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    
    fig_clust.update_traces(textposition='top center', marker=dict(size=12, edgecolor='black', line=dict(width=1)))
    
    fig_clust.update_layout(
        title="K-Means Cluster Demarcation on 2D PCA Space",
        xaxis_title="Principal Component 1",
        yaxis_title="Principal Component 2",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#f1f5f9',
        xaxis=dict(gridcolor='#334155'),
        yaxis=dict(gridcolor='#334155')
    )
    
    st.plotly_chart(fig_clust, use_container_width=True)
    
    # Table of stocking strategies
    st.subheader("Segment Analysis & Inventory Strategies")
    
    strategy_mapping = {
        'High Volume, High Volatility': {
            'Stocking Strategy': 'Safety Stock Policy (Dynamic Buffers)',
            'Action Plan': 'Maintain 2-3 weeks of safety buffer. Run bi-weekly order frequency. Set up triggers for rapid replenishment on high-demand items (e.g. Chairs, Phones).'
        },
        'High Value, High Ticket': {
            'Stocking Strategy': 'Just-In-Time (JIT) / Order-On-Demand',
            'Action Plan': 'Avoid locking capital. Do not keep heavy warehouse stock of high-cost items (e.g. Copiers, Machines). Ship directly from manufacturer when possible.'
        },
        'Low Volume, Low Volatility': {
            'Stocking Strategy': 'Automated Re-ordering (Min-Max System)',
            'Action Plan': 'Set fixed minimum and maximum stock limits. Reorder automatically when threshold is crossed. Keep low safety stock buffers since demand is highly stable.'
        },
        'Moderate Volume, Growing': {
            'Stocking Strategy': 'Active Growth Stocking (Periodic Adjustments)',
            'Action Plan': 'Increase order limits dynamically by 10-15% quarterly to support positive YoY growth trend without causing capital constraints.'
        }
    }
    
    # Add strategy details to table
    df_clusters['Stocking Strategy'] = df_clusters['Cluster_Label'].map(lambda x: strategy_mapping.get(x, {}).get('Stocking Strategy', 'Standard'))
    df_clusters['Action Plan'] = df_clusters['Cluster_Label'].map(lambda x: strategy_mapping.get(x, {}).get('Action Plan', 'Standard'))
    
    # Format table for display
    display_table = df_clusters[['Sub-Category', 'Cluster_Label', 'Total_Sales', 'AOV', 'YoY_Growth', 'Stocking Strategy', 'Action Plan']].copy()
    display_table['Total_Sales'] = display_table['Total_Sales'].map(lambda x: f"${x:,.2f}")
    display_table['AOV'] = display_table['AOV'].map(lambda x: f"${x:,.2f}")
    display_table['YoY_Growth'] = display_table['YoY_Growth'].map(lambda x: f"{x:+.2f}%")
    
    display_table = display_table.rename(columns={
        'Cluster_Label': 'Demand Segment',
        'Total_Sales': 'Total Sales ($)',
        'AOV': 'Average Order Value ($)',
        'YoY_Growth': 'Average YoY Growth'
    })
    
    st.dataframe(display_table, use_container_width=True)
