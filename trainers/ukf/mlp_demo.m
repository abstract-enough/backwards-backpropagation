square_matrix_size = 100;

discriminant_matrix = zeros(square_matrix_size);

for i = 1:square_matrix_size
    
    for j = 1:square_matrix_size
        
        discriminant_matrix(i,j) = norm([i-square_matrix_size/2, j-square_matrix_size/2]) * (1/2)^(1/2)/ square_matrix_size*2;
        
    end
end
discriminant_figure = figure;
imshow(discriminant_matrix);
title('two classes');
pause;
close(discriminant_figure);

[x_indices, y_indices] = ind2sub(size(discriminant_matrix), 1:numel(discriminant_matrix));

all_indices_shuffled = randperm(numel(discriminant_matrix));

training_indices = 1:10000;%all_indices_shuffled(1:round(length(all_indices_shuffled)/10));
validation_indices = 1:numel(discriminant_matrix);

training_inputs = [x_indices(training_indices)', y_indices(training_indices)'];
validation_inputs = [x_indices(validation_indices)', y_indices(validation_indices)'];

training_targets = discriminant_matrix(training_indices)';
validation_targets = discriminant_matrix(validation_indices)';

number_of_hidden_units = 10;
mlp_demo_object = mlp_demo_class(number_of_hidden_units, validation_inputs, validation_targets);

batch_size_percentage = 10;
ukf_trainer_object = ukf_trainer(mlp_demo_object, batch_size_percentage, training_inputs, training_targets);

while true
 	ukf_trainer_object = ukf_trainer_object.process_training_epoch();
end
