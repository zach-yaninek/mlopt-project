#!/usr/bin/env julia

# Solve continuous county crew allocations with a shared fleet limit.
# Each county has a separate weighted demand distribution. Additive expected
# loss only needs these marginal distributions, without any joint scenario model.

using JuMP
import Gurobi

struct DemandPoint
    demand::Float64
    probability::Float64
end

"""Start a silent, single-threaded Gurobi environment for the entire batch."""
function allocation_environment()
    return Gurobi.Env(Dict{String,Any}(
        "OutputFlag" => 0,
        "Threads" => 1,
        "Method" => 1,
        "FeasibilityTol" => 1e-9,
        "OptimalityTol" => 1e-9,
    ))
end

"""Sort, normalize, and combine demand points that share a breakpoint."""
function demand_support(points)
    isempty(points) && throw(ArgumentError("A county must have at least one demand scenario"))
    by_demand = Dict{Float64,Float64}()
    for point in points
        if !(isfinite(point.demand) && point.demand >= 0 &&
             isfinite(point.probability) && point.probability >= 0)
            throw(ArgumentError("Demand and probability must be finite and nonnegative"))
        end
        if point.probability > 0
            demand = point.demand == 0 ? 0.0 : point.demand
            by_demand[demand] = get(by_demand, demand, 0.0) + point.probability
        end
    end
    demands = sort!(collect(keys(by_demand)))
    mass = sum(demand -> by_demand[demand], demands; init = 0.0)
    isapprox(mass, 1.0; atol = 1e-8, rtol = 0) ||
        throw(ArgumentError("County scenario probabilities sum to $mass rather than 1"))
    return [DemandPoint(demand, by_demand[demand] / mass) for demand in demands]
end

"""Return the smallest unconstrained minimizer of a county's expected loss."""
function minimum_dispatch(support, shortage_cost, idle_cost)
    shortage_cost == 0 && return 0.0
    fractile = shortage_cost / (shortage_cost + idle_cost)
    cumulative = 0.0
    for point in support
        cumulative += point.probability
        if cumulative >= fractile || isapprox(cumulative, fractile; atol = 4eps(Float64), rtol = 0)
            return point.demand
        end
    end
    return last(support).demand
end

"""Add supporting lines for one county's convex, piecewise-linear expected loss."""
function constrain_expected_cost!(model, crews, cost, support, shortage_cost, idle_cost)
    # Below the first demand breakpoint, all demand is short. Crossing a
    # breakpoint changes its probability mass from shortage to idle cost.
    slope = -shortage_cost
    intercept = shortage_cost * sum(point -> point.demand * point.probability, support)
    @constraint(model, cost >= slope * crews + intercept)
    for point in support
        increment = (shortage_cost + idle_cost) * point.probability
        slope += increment
        intercept -= increment * point.demand
        @constraint(model, cost >= slope * crews + intercept)
    end
    return
end

"""Evaluate the original weighted shortage and idle loss for one allocation."""
function expected_county_loss(crews, support, shortage_cost, idle_cost)
    return sum(support) do point
        shortage = max(0.0, point.demand - crews)
        idle = max(0.0, crews - point.demand)
        point.probability * (shortage_cost * shortage + idle_cost * idle)
    end
end

"""
    solve_expected_allocation(env, fleet, shortage_cost, idle_cost, distributions)

Allocate a single fleet across the counties in `distributions`. Fleet, demand,
and allocation use the same continuous crew-equivalent units. Each distribution
contains `DemandPoint`s with probabilities summing to one. Return crew quantities
and county costs in input order, plus the storm's total expected loss.
"""
function solve_expected_allocation(env, fleet, shortage_cost, idle_cost, distributions)
    isempty(distributions) && throw(ArgumentError("A case must have at least one county"))
    if !(isfinite(fleet) && fleet >= 0 && isfinite(shortage_cost) && shortage_cost >= 0 &&
         isfinite(idle_cost) && idle_cost >= 0 && 0 < shortage_cost + idle_cost < Inf)
        throw(ArgumentError("Fleet and costs must be finite and nonnegative, with a positive cost"))
    end
    supports = demand_support.(distributions)
    optimizer = Gurobi.Optimizer(env)
    try
        model = direct_model(optimizer)
        set_string_names_on_creation(model, false)
        counties = eachindex(supports)
        # Beyond this bound each county's cost is flat or increasing.
        # Removing that range avoids dispatching on zero marginal benefit.
        bounds = [minimum_dispatch(support, shortage_cost, idle_cost) for support in supports]
        @variable(model, 0 <= crews[county in counties] <= bounds[county])
        @variable(model, costs[counties] >= 0)
        @constraint(model, sum(crews) <= fleet)
        for county in counties
            constrain_expected_cost!(
                model, crews[county], costs[county], supports[county], shortage_cost, idle_cost,
            )
        end
        @objective(model, Min, sum(costs))
        optimize!(model)
        if termination_status(model) != MOI.OPTIMAL || primal_status(model) != MOI.FEASIBLE_POINT
            error("Expected-loss LP returned $(termination_status(model)) / $(primal_status(model))")
        end

        allocation = collect(value.(crews))
        tolerance = 1e-7 * max(1.0, fleet)
        if any(x -> !isfinite(x) || x < -tolerance, allocation) || sum(allocation) > fleet + tolerance
            error("Expected-loss LP returned an infeasible allocation")
        end
        allocation = max.(0.0, allocation)
        used = sum(allocation)
        if used > fleet
            allocation .*= fleet / used
        end

        county_losses = [
            expected_county_loss(allocation[county], supports[county], shortage_cost, idle_cost)
            for county in counties
        ]
        total_loss = sum(county_losses)
        isapprox(total_loss, objective_value(model); atol = 1e-6, rtol = 1e-7) ||
            error("Expected loss from the returned allocation disagrees with the LP objective")
        return (; crews = allocation, county_losses, total_loss)
    finally
        finalize(optimizer)
    end
end

"""Solve a case in county index order and append its dispatch to the output."""
function write_case!(output, env, problem, counties, fleet, shortage_cost, idle_cost)
    county_indices = sort!(collect(keys(counties)))
    if isempty(county_indices) || county_indices != collect(1:length(county_indices))
        throw(ArgumentError("Problem $problem must have county indices starting at 1 without gaps"))
    end
    distributions = [counties[index] for index in county_indices]
    result = solve_expected_allocation(env, fleet, shortage_cost, idle_cost, distributions)
    for (county, crews) in enumerate(result.crews)
        println(output, problem, ',', county, ',', crews)
    end
    return
end

"""Read contiguous problem groups from the numeric scenario CSV and solve each LP."""
function solve_batch!(source, output, env, fleet, shortage_cost, idle_cost)
    expected_header = "problem_id,county_index,demand_crews,weight"
    readline(source) == expected_header || throw(ArgumentError("Expected header $expected_header"))
    println(output, "problem_id,county_index,crews")
    problem = 1
    counties = Dict{Int,Vector{DemandPoint}}()
    for (line_index, line) in enumerate(eachline(source))
        fields = split(line, ',')
        length(fields) == 4 || throw(ArgumentError("Expected four fields at CSV line $(line_index + 1)"))
        next_problem = tryparse(Int, fields[1])
        county = tryparse(Int, fields[2])
        demand = tryparse(Float64, fields[3])
        probability = tryparse(Float64, fields[4])
        if isnothing(next_problem) || isnothing(county) || isnothing(demand) || isnothing(probability)
            throw(ArgumentError("Invalid numeric field at CSV line $(line_index + 1)"))
        end
        if !(county > 0 && isfinite(demand) && demand >= 0 && isfinite(probability) && probability > 0)
            throw(ArgumentError("Invalid county, demand or weight at CSV line $(line_index + 1)"))
        end
        if next_problem != problem
            if next_problem != problem + 1 || isempty(counties)
                throw(ArgumentError("Expected problem $problem or its successor at CSV line $(line_index + 1)"))
            end
            write_case!(output, env, problem, counties, fleet, shortage_cost, idle_cost)
            empty!(counties)
            problem = next_problem
        end
        push!(get!(() -> DemandPoint[], counties, county), DemandPoint(demand, probability))
    end
    write_case!(output, env, problem, counties, fleet, shortage_cost, idle_cost)
    return problem
end

"""Run the batch CLI and replace the output only after all solves succeed."""
function main(args)
    length(args) == 5 || throw(ArgumentError(
        "Usage: julia solve_expected_allocation.jl INPUT.csv OUTPUT.csv BUDGET SHORTAGE_COST IDLE_COST",
    ))
    source_path, output_path = abspath.(args[1:2])
    source_path != output_path || throw(ArgumentError("Input and output paths must differ"))
    fleet, shortage_cost, idle_cost = parse.(Float64, args[3:5])
    env = allocation_environment()
    try
        problem_count = open(source_path) do source
            mktemp(dirname(output_path)) do temporary_path, output
                count = solve_batch!(source, output, env, fleet, shortage_cost, idle_cost)
                close(output)
                mv(temporary_path, output_path; force = true)
                count
            end
        end
        println("Solved $problem_count expected-loss allocation problems.")
    finally
        finalize(env)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main(ARGS)
end
