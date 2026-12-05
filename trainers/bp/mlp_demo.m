function main_demo()
close all;
square_matrix_size = 100;

discriminant_matrix = zeros(square_matrix_size);

for i = 1:square_matrix_size
    
    for j = 1:square_matrix_size
        
discriminant_matrix(i,j) = ...
    norm([i-square_matrix_size/2, j-square_matrix_size/2]) * ...
    (1/2)^(1/2)/ square_matrix_size*2;        

    end
end

discriminant_figure = figure;
imshow(discriminant_matrix);
title('regression problem');
pause;
close(discriminant_figure);

[x_indices, y_indices] = ind2sub(size(discriminant_matrix),...
                            1:numel(discriminant_matrix));


hidden_layer_size = 10;
input_to_hidden_weights = (rand(3, hidden_layer_size)-0.5)/10;
hidden_to_output_weights = (rand(hidden_layer_size + 1, 1)-0.5)/10;
number_of_weight_matrices = 2;

while true % keep training
    %stochastic batches
    all_indices_shuffled = randperm(numel(discriminant_matrix));

    inputs = [x_indices(all_indices_shuffled)', y_indices(all_indices_shuffled)'];

    
    number_of_inputs = size(inputs,1);
    batch_size = 5;
    
    
    
    weight_matrix_dimensions = ...
    [...    
     max([size(input_to_hidden_weights,1),...
          size(hidden_to_output_weights,1)]),...
     max([size(input_to_hidden_weights,2),...
          size(hidden_to_output_weights,2)]),...
     number_of_weight_matrices];
                                
    error = 0;
    for batch_index = 1:batch_size:number_of_inputs
        
        jacobian = [];
        for input_index = 0:(batch_size-1)
            
            input = inputs(batch_index + input_index, :)';
            target = discriminant_matrix(input(1),input(2));
            input = [input;50]; %#ok<AGROW>
            
            
            
            
            input_signal = ...
            struct('io_value',num2cell(input),...
                   'past_weight_partials',...
                   deal(zeros(weight_matrix_dimensions)));
            
            hidden_signal = io_node(input_signal, ...
                                    input_to_hidden_weights,... 
                                    1, 'sigmoid');
            
            hidden_signal(end+1).io_value = 50; %#ok<SAGROW>
            hidden_signal(end).past_weight_partials = zeros(weight_matrix_dimensions);
                                
                                
            output_signal = io_node(hidden_signal,hidden_to_output_weights,...
                                    2,'sigmoid');
            error = error + abs(output_signal.io_value-target);
            jacobian = [jacobian, ...
                        ...
                            reshape((output_signal.io_value-target)*...
                            output_signal.past_weight_partials,[],1)...
                        ]; %#ok<AGROW>
        end

        for update_index = 1:batch_size
            weight_update = reshape(jacobian(:,update_index),weight_matrix_dimensions);
            
    input_to_hidden_weights = input_to_hidden_weights - ...
    0.001*reshape(weight_update(1:size(input_to_hidden_weights,1),...
                                1:size(input_to_hidden_weights,2),1),...
                                size(input_to_hidden_weights));
        
    hidden_to_output_weights = hidden_to_output_weights - ...
    0.001*reshape(weight_update(1:size(hidden_to_output_weights,1),...
                                1:size(hidden_to_output_weights,2),2),...
                                size(hidden_to_output_weights));
                        
        end
        
        
        
    end
    disp(error/batch_index);%average error
    %quick validation
        output = zeros(square_matrix_size);
        for i = 1:square_matrix_size
    
            for j = 1:square_matrix_size
            
                input = [i,j,50];
                hidden_layer = 1./(1+exp(-1*input*input_to_hidden_weights));
                output(i,j) = 1./(1+exp(-1*[hidden_layer,50]*...
                                        hidden_to_output_weights));
       
            end
        end

        imshow(output);

        pause(0.1);
    
end

end