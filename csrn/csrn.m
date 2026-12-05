classdef csrn
    
    properties
        
        number_of_recurrent_units_per_cell;
        number_of_neighbors_per_cell = 4;
        number_of_inputs_per_cell = 2;
        
        shared_weight_matrix;
        weight_matrices_dimensions;
        
    end
    
    methods
        
        function csrn_object = csrn( recurrent_units )
            
            csrn_weight_matrix_rows = csrn_object.number_of_inputs_per_cell + csrn_object.number_of_neighbors_per_cell + recurrent_units;
            csrn_weight_matrix_columns = recurrent_units;
            
            csrn_object.shared_weight_matrix = (rand(csrn_weight_matrix_rows, csrn_weight_matrix_columns)-0.5)/10;
            
            csrn_object.weight_matrices_dimensions = [csrn_weight_matrix_rows, csrn_weight_matrix_columns, 1];
            
            csrn_object.number_of_recurrent_units_per_cell = recurrent_units;
            
        end
        
        function [csrn_object, output_power_level_grid, varargout] = ...
                run_grid( csrn_object, power_level_grid_input, power_flag_grid, varargin) %targets in -> jacobian out
            
            if length(varargin) == 1
                power_level_grid_target = varargin{1};
                backpropagate = true;
            else
                backpropagate = false;
            end
            
            grid_size = size(power_level_grid_input);
            
            
            neighbor_start_index = csrn_object.number_of_inputs_per_cell + 1;%2 external inputs
            recurrent_start_index = csrn_object.number_of_neighbors_per_cell + neighbor_start_index;
            recurrent_end_index = recurrent_start_index + csrn_object.number_of_recurrent_units_per_cell - 1;
            
            initial_neighbor_inputs = zeros(grid_size(1),grid_size(2),csrn_object.number_of_neighbors_per_cell);
            initial_recurrent_inputs = zeros(grid_size(1),grid_size(2),csrn_object.number_of_recurrent_units_per_cell);
            
            initial_inputs = cat(3,...
            power_level_grid_input, power_flag_grid, initial_neighbor_inputs, initial_recurrent_inputs);
            
            
            node_signals = cell(grid_size);
            for row = 1:grid_size(1)
                for col = 1:grid_size(2)
            
                    input_row_vector = reshape(initial_inputs(row,col,:),1,[]);
                    
                    if backpropagate
                        
                        node_signals{row,col} = struct(...
                            'io_value', num2cell(input_row_vector),...
                            'past_weight_partials',deal(zeros(csrn_object.weight_matrices_dimensions)));
                        
                    else

                        node_signals{row,col} = struct(...
                            'io_value', num2cell(input_row_vector));
                        
                    end
                    
                end
            end
            
            for core_iteration = 1:20
                
                %recurrency
                for row = 1:grid_size(1)
                    for col = 1:grid_size(2)
                        
                        node_signals{row, col}(recurrent_start_index : recurrent_end_index) = ...
                            io_node(...
                            node_signals{row,col},...
                            csrn_object.shared_weight_matrix,...
                            1,...%only one weight matrix in this network
                            'tanh');
                    
                    end
                end
                
                %neighbors
                for to_row = 1:grid_size(1)
                    for to_col = 1:grid_size(2)
                        
                        %from NORTH output to SOUTH neighbor
                        if to_row == 1
                            from_row = 1;
                        else
                            from_row = to_row - 1;
                        end
                        from_col = to_col;
                        
                        neighbor_input_1 = ...
                        node_signals{from_row,from_col}(end);
                        
                        %from EAST output to WEST neighbor
                        from_row = to_row;
                        if to_col == 1
                            from_col = 1;
                        else
                            from_col = to_col - 1;
                        end
                        
                        neighbor_input_2 = ...
                        node_signals{from_row,from_col}(end);
                        
                        %from SOUTH output to NORTH neighbor
                        if to_row == grid_size(1)
                            from_row = grid_size(1);
                        else
                            from_row = to_row + 1;
                        end
                        from_col = to_col;
                        
                        neighbor_input_3 = ...
                        node_signals{from_row,from_col}(end);
                        
                        %from WEST output to EAST neighbor
                        from_row = to_row;
                        if to_col == grid_size(2)
                            from_col = grid_size(2);
                        else
                            from_col = to_col + 1;
                        end
                        
                        neighbor_input_4 = ...
                        node_signals{from_row,from_col}(end);
                        
                        node_signals{to_row,to_col}(...
                        (0:3)+neighbor_start_index)=...
                        [neighbor_input_1,...
                         neighbor_input_2,...
                         neighbor_input_3,...
                         neighbor_input_4];
                        
                    end
                end
                
            end
            
            output_signals = cell(grid_size);
            for row = 1:grid_size(1)
                for col = 1:grid_size(2)
                    output_signals{row,col} = node_signals{row,col}(end);
                end
            end
            
            if backpropagate
                
                jacobian = zeros(prod(csrn_object.weight_matrices_dimensions),prod(grid_size));
                
                jacobian_index = 1;
                for row = 1:grid_size(1)
                    for col = 1:grid_size(2)
                        jacobian(:,jacobian_index) = ...
                            (output_signals{row,col}.io_value-power_level_grid_target(row,col))*...
                            reshape(output_signals{row,col}.past_weight_partials,[],1);
                        jacobian_index = jacobian_index + 1;
                    end
                end
                
                varargout = cell(1);
                varargout{1} = jacobian;
                
            else
                
                varargout = {};
                
            end
            
            output_power_level_grid = zeros(size(power_level_grid_input));
            for row = 1:grid_size(1)
                for col = 1:grid_size(2)
                    output_power_level_grid(row,col) = output_signals{row,col}.io_value;
                end
            end
            
        end
        
    end
    
end

